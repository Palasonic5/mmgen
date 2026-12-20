#!/bin/bash
# Round 26 T1: SynGR tokenizer on ONE target dataset (inside the container). SynGR's own code (third_party/SynGR, a snapshot copy in
# $SG), its shipped settings (index/script/run_cross_rqvae.sh + gen_code_dis.sh) with ONE change: --datasets $D (target domain only;
# shipped = 9 domains jointly). Output: $DATA/$D/$D.index_{lemb,vitemb}_syngr.json (+ sha256), logs + stats in mmgen_runs/syngr/$D/tok/.
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
: "${D:?}" "${SG:?}"
DATA=$MMGEN_ROOT/mmgen_runs/data; REPO=$MMGEN_ROOT/mmgen
O=$MMGEN_ROOT/mmgen_runs/syngr/$D/tok; mkdir -p $O
# numpy >= 2 prints np.int64 inside str(code) -> SynGR's string de-dup would miss collisions; legacy printing = SynGR's numpy 1.24
LEGACY="import sys, runpy, numpy as np; np.set_printoptions(legacy='1.25'); s=sys.argv[1]; sys.argv=sys.argv[1:]; runpy.run_path(s, run_name='__main__')"
cd $SG/index
if [ ! -f $O/best_image_collision_model.pth ] || [ ! -f $O/train.done ]; then
  echo "== $D SynGR cross RQ-VAE"; date
  python -u main.py --num_emb_list 256 256 256 256 --sk_epsilons 0.0 0.0 0.0 0.003 --device ${DEV:-cpu} --datasets $D \
    --ckpt_dir $O --data_root $DATA --text_embedding_file .emb-llama-td.npy --image_embedding_file .emb-ViT-L-14.npy \
    --eval_step 5 --batch_size 4096 --begin_cross_layer 0 --use_cross_rq --text_contrast_weight 0.001 --image_contrast_weight 0.001 \
    --epochs ${TOK_EPOCHS:-500} > $O/train.log 2>&1
  touch $O/train.done
fi
for MOD in text image; do
  TAG=$([ $MOD = text ] && echo lemb || echo vitemb)
  echo "== $D SIDs $MOD"; date
  python -u -c "$LEGACY" generate_indices_distance_mul.py --datasets $D --data_root $DATA --text_embedding_file .emb-llama-td.npy \
    --image_embedding_file .emb-ViT-L-14.npy --device ${DEV:-cpu} --ckpt_path $O/best_${MOD}_collision_model.pth \
    --output_file .index_${TAG}_syngr${TOK_SUFFIX:-}.json --content $MOD > $O/gen_$MOD.log 2>&1
  python $REPO/sbatch/tools/sid_stats.py --index $DATA/$D/$D.index_${TAG}_syngr${TOK_SUFFIX:-}.json --gen_log $O/gen_$MOD.log --out $O/sid_stats_$MOD.json
done
(cd $DATA/$D && sha256sum $D.index_lemb_syngr${TOK_SUFFIX:-}.json $D.index_vitemb_syngr${TOK_SUFFIX:-}.json) > $O/index.sha256
cat $O/sid_stats_text.json $O/sid_stats_image.json; echo; tail -4 $O/train.log
