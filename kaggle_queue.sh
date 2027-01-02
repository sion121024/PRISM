#!/usr/bin/env bash
# GPU runs waiting for the Kaggle weekly quota (T4, 3,000 s each, enwik8 90M, AMP).
# Kaggle allows 2 concurrent GPU runs: launch in pairs, pull results, then the next pair.
#   bash kaggle_queue.sh 1   # context 512, seed 1 (PRISM-U + Transformer)
#   bash kaggle_queue.sh 2   # PRISM-U episodic window 512 (seed 0) + Mamba (param-matched, block 256)
#   bash kaggle_queue.sh 3   # Mamba rerun (fp32 parallel scan) + window 512 seed 1
#   bash kaggle_queue.sh 4   # 36M scale-up, context 512 (PRISM-U vs Transformer)
#   bash kaggle_queue.sh 8   # Mamba-2 36M baseline (2 seeds)
#   bash kaggle_queue.sh 9   # training context 4,096 (10M, PRISM-U vs Transformer)
#   bash kaggle_queue.sh 10  # GPU profile of the 36M step (throughput gap)
#   bash kaggle_queue.sh 11  # 36M 4h PRISM-U rerun with the divergence guard
#   bash kaggle_queue.sh 12  # fp16 hypothesis test: divergent config with fp32 inner descent
#   bash kaggle_queue.sh 13  # divergence trace (--diag) of the divergent 36M config
set -e
cd "$(dirname "$0")"
COMMON="--device cuda --n_train 90000000 --n_val 100000 --steps 4000 --time_budget 3000 --amp --out results_lm.json"
PRISM="--models prismu --lr 0.002 --d_model 416 --layers 4 --d 256 --emb 128 --heads 8 --d_head 32 --dec_hidden 384 \
 --K 4 --K_lo 1 --K_hi_prob 0.1 --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2"
TF="--models transformer --lr 0.001 --d_model 384 --layers 4 --heads 8 --d_head 32 --tf_d 464"
B512="--block 512 --batch_size 8 --eval_bs 4"
B256="--block 256 --batch_size 16 --eval_bs 8"
case "$1" in
  1) python kaggle_run.py push prismu-gpu-b512s1 exp_lm.py $COMMON $B512 $PRISM --epi 256 --seed 1
     python kaggle_run.py push tf-gpu-b512s1 exp_lm.py $COMMON $B512 $TF --tf_window 512 --seed 1 ;;
  2) python kaggle_run.py push prismu-gpu-b512e512 exp_lm.py $COMMON $B512 $PRISM --epi 512 --seed 0
     # MambaLM is a pure-PyTorch scan (no fused kernel): record its step count next to the result
     python kaggle_run.py push mamba-gpu-b256 exp_lm.py $COMMON $B256 --models mamba --lr 0.002 --layers 4 \
       --d_model 416 --d 256 --emb 128 --heads 8 --d_head 32 --dec_hidden 384 --mlp 2.6667 --epi 256 --shift_key \
       --solver picard --seed 0 ;;
  3) # Mamba rerun with the fp32 parallel scan (the first run went NaN under fp16) + window-512 seed 1
     python kaggle_run.py push mamba-gpu-b256p exp_lm.py $COMMON $B256 --models mamba --lr 0.002 --layers 4 \
       --d_model 416 --d 256 --emb 128 --heads 8 --d_head 32 --dec_hidden 384 --mlp 2.6667 --epi 256 --shift_key \
       --solver picard --seed 0
     python kaggle_run.py push prismu-gpu-b512e512s1 exp_lm.py $COMMON $B512 $PRISM --epi 512 --seed 1 ;;
  4) # scale-up ×3.5: 36M params, 6 layers, context 512, same 3,000 s (PRISM-U window 512 vs Transformer full 512)
     python kaggle_run.py push prismu-gpu-36m-lr12 exp_lm.py $COMMON $B512 --models prismu --lr 0.0012 --d_model 640 \
       --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 4 --K_lo 1 --K_hi_prob 0.1 \
       --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 --seed 0
     python kaggle_run.py push tf-gpu-36m exp_lm.py $COMMON $B512 --models transformer --lr 0.001 --layers 6 \
       --heads 8 --d_head 32 --tf_d 704 --seed 0 ;;
  5) # 36M seed 1 (reproducibility of the -4.7% gap)
     python kaggle_run.py push prismu-gpu-36m-s1 exp_lm.py $COMMON $B512 --models prismu --lr 0.0012 --d_model 640 \
       --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 4 --K_lo 1 --K_hi_prob 0.1 \
       --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 --seed 1
     python kaggle_run.py push tf-gpu-36m-s1 exp_lm.py $COMMON $B512 --models transformer --lr 0.001 --layers 6 \
       --heads 8 --d_head 32 --tf_d 704 --seed 1 ;;
  6) # 36M with precond="cap" (stability bound only when E sharpens): seed 1 (diverged without) + seed 0 (cost check)
     for sd in 0 1; do
     python kaggle_run.py push prismu-gpu-36m-cap-s$sd exp_lm.py $COMMON $B512 --models prismu --lr 0.0012 --d_model 640 \
       --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 4 --K_lo 1 --K_hi_prob 0.1 \
       --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 --layer_kw '{"precond": "cap"}' --seed $sd
     done ;;
  9) # long context, trained at 4,096 (the open weakness: old 1.75M run lost 1.673 vs 1.482). 10M, same tokens/batch
     # (4096 × 1), PRISM-U window 512 + cap vs Transformer full 4,096 attention.
     B4K="--block 4096 --batch_size 1 --eval_bs 1"
     python kaggle_run.py push prismu-gpu-ctx4k exp_lm.py $COMMON $B4K $PRISM --epi 512 --layer_kw '{"precond": "cap"}' --seed 0
     python kaggle_run.py push tf-gpu-ctx4k exp_lm.py $COMMON $B4K $TF --seed 0 ;;
  9p|9t) # the two halves of 9, one at a time when only one GPU slot is free
     B4K="--block 4096 --batch_size 1 --eval_bs 1"
     if [ "$1" = 9p ]; then
       python kaggle_run.py push prismu-gpu-ctx4k exp_lm.py $COMMON $B4K $PRISM --epi 512 --layer_kw '{"precond": "cap"}' --seed 0
     else
       python kaggle_run.py push tf-gpu-ctx4k exp_lm.py $COMMON $B4K $TF --seed 0
     fi ;;
  11) # 36M 4× budget, PRISM-U rerun with the divergence guard (the first 4h run went NaN at ~12K steps)
     python kaggle_run.py push prismu-gpu-36m-cap-4h-g exp_lm.py $COMMON $B512 --time_budget 14400 --models prismu \
       --lr 0.0012 --d_model 640 --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 4 --K_lo 1 \
       --K_hi_prob 0.1 --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 \
       --layer_kw '{"precond": "cap"}' --guard 500 --diag 1000 --seed 0 ;;
  12) # fp16 hypothesis: the original divergent 36M config (lr 2e-3, no precond, NaN at ~3K steps) with only the
     # inner descent moved to fp32. No guard, so a divergence shows. If it trains, fp16 in the descent was the cause.
     python kaggle_run.py push prismu-gpu-36m-lr2-fp32 exp_lm.py $COMMON $B512 --models prismu --lr 0.002 --d_model 640 \
       --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 4 --K_lo 1 --K_hi_prob 0.1 \
       --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 --layer_kw '{"fp32_descent": true}' \
       --guard 0 --seed 0 ;;
  13) # divergence trace: the divergent 36M config (lr 2e-3, no precond, NaN at ~3.5K steps) with --diag every 100
     # steps (loss, pre-clip grad norm, per-layer beta/gain/pi/alpha/weight norms). fp32_descent did not prevent it.
     python kaggle_run.py push prismu-gpu-36m-diag exp_lm.py $COMMON $B512 --time_budget 1500 --models prismu --lr 0.002 \
       --d_model 640 --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 4 --K_lo 1 \
       --K_hi_prob 0.1 --mlp 2.6667 --shift_key --solver picard --k_sweep 1 --epi 512 --guard 0 --diag 100 --seed 0 ;;
  14) # same trace pair, now with activations (layer-out rms, last x rms, logits at K=1/4): without and with the cap
     for pc in none cap; do
     LK='{}'; [ $pc = cap ] && LK='{"precond": "cap"}'
     python kaggle_run.py push prismu-gpu-36m-diag-$pc exp_lm.py $COMMON $B512 --time_budget 1500 --models prismu \
       --lr 0.002 --d_model 640 --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 4 --K_lo 1 \
       --K_hi_prob 0.1 --mlp 2.6667 --shift_key --solver picard --k_sweep 1 --epi 512 --layer_kw "$LK" --guard 0 \
       --diag 100 --seed 0
     done ;;
  10) # where the 36M PRISM-U step time goes (vs Transformer): ablations + eager CUDA profile, batch 8 × 512
     python kaggle_run.py push prof-gpu-36m prof_short.py --device cuda --size 36m --B 8 --T 512 --amp ;;
  20) # seed 1 of the 4,096-context headline (PRISM-U 1.363 vs GDN 1.471 / Mamba-2 1.517 / Transformer 1.828, seed 0)
     B4K="--block 4096 --batch_size 1 --eval_bs 1"
     python kaggle_run.py push prismu-gpu-ctx4k-s1 exp_lm.py $COMMON $B4K $PRISM --epi 512 --layer_kw '{"precond": "cap"}' --seed 1 ;;
  22) # the K=2 deep tail (36M / 512 default since queues 17 / 19) at context 4,096, seed 0: compare with 1.3633
     B4K="--block 4096 --batch_size 1 --eval_bs 1"
     P2="${PRISM/--K 4 /--K 2 }"
     python kaggle_run.py push prismu-gpu-ctx4k-k2tail exp_lm.py $COMMON $B4K $P2 --epi 512 --layer_kw '{"precond": "cap"}' --seed 0 ;;
  23) # 36M 4h tie-break (queue 11: PRISM-U 1.2692 vs Transformer 1.2768): same run with the K=2 deep tail
     python kaggle_run.py push prismu-gpu-36m-4h-k2tail exp_lm.py $COMMON $B512 --time_budget 14400 --models prismu \
       --lr 0.0012 --d_model 640 --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 2 --K_lo 1 \
       --K_hi_prob 0.1 --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 \
       --layer_kw '{"precond": "cap"}' --guard 500 --diag 1000 --seed 0 ;;
  24) # seed 1 of queue 22 (K=2 deep tail at context 4,096; seed 0 1.3543)
     B4K="--block 4096 --batch_size 1 --eval_bs 1"
     P2="${PRISM/--K 4 /--K 2 }"
     python kaggle_run.py push prismu-gpu-ctx4k-k2tail-s1 exp_lm.py $COMMON $B4K $P2 --epi 512 --layer_kw '{"precond": "cap"}' --seed 1 ;;
  21) # seed 1 of the strongest 4,096 baseline (GDN)
     B4K="--block 4096 --batch_size 1 --eval_bs 1"
     python kaggle_run.py push gdn-gpu-ctx4k-s1 exp_lm.py $COMMON $B4K --models gdn_mlp --lr 0.002 \
       --d_model 384 --layers 9 --heads 12 --d_head 32 --seed 1 ;;
  19) # seed 1 of queue 17 (K=2 deep tail, new GPU default): confirm the −0.007…−0.013 gain over the K=4 tail
     python kaggle_run.py push prismu-gpu-36m-cap-k2tail-s1 exp_lm.py $COMMON $B512 --models prismu --lr 0.0012 --d_model 640 \
       --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 2 --K_lo 1 --K_hi_prob 0.1 \
       --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 --layer_kw '{"precond": "cap"}' --seed 1 ;;
  18) # probe from the queue 10 profile: the episodic SDPA showed up as an fp32 kernel (fmha_cutlass*_f32, 11% of CUDA
     # time) although EPI_FP16 is on; print the dtype that reaches SDPA, and re-time CONV_SHIFT and the K mixes with
     # both CUDA graphs warmed (the profile's "run mix" 745 ms timed a K=4 graph capture)
     python kaggle_run.py push probe-epi-36m probe_epi.py --device cuda ;;
  7) # 36M, 4× budget (14,400 s): does the gap hold once both are less undertrained?
     L="--device cuda --n_train 90000000 --n_val 100000 --steps 4000 --time_budget 14400 --amp --out results_lm.json"
     python kaggle_run.py push prismu-gpu-36m-cap-4h exp_lm.py $L $B512 --models prismu --lr 0.0012 --d_model 640 \
       --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 4 --K_lo 1 --K_hi_prob 0.1 \
       --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 --layer_kw '{"precond": "cap"}' --seed 0
     python kaggle_run.py push tf-gpu-36m-4h exp_lm.py $L $B512 --models transformer --lr 0.001 --layers 6 \
       --heads 8 --d_head 32 --tf_d 704 --seed 0 ;;
  8) # GPU SSM baseline, done right: Mamba-2 (SSD) via fla fused kernel, 36M (d 704 × 12 layers = 37.2M), 3,000 s
     for sd in 0 1; do
     python kaggle_run.py push mamba2-gpu-36m-s$sd exp_lm.py $COMMON $B512 --models mamba2 --lr 0.002 \
       --m2_d 704 --m2_layers 12 --m2_state 64 --seed $sd
     done ;;
  16) # does the occasional deep inner clock (K=4 on 10% of steps) earn its cost at 36M / 512? Eval at K=1 is best
     # (1.269 < mixed), and K=4 steps cost ~4 sweeps. Same as 6 (seed 0, 3,000 s, scoreboard 1.395) but trained at K=1
     # only; the inner clock still descends E once per token, and k_sweep still measures deeper K at test time.
     python kaggle_run.py push prismu-gpu-36m-cap-k1only exp_lm.py $COMMON $B512 --models prismu --lr 0.0012 --d_model 640 \
       --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 1 --K_lo 1 --K_hi_prob 0 \
       --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 --layer_kw '{"precond": "cap"}' --seed 0 ;;
  17) # cheaper deep tail: K=2 (not 4) on 10% of steps. Queue 16 showed K=1-only gains steps (+16%) but breaks deeper K;
     # this keeps the dual clock safe at ~half the tail cost. Same as 6 / 16 otherwise (seed 0, 36M, 512, 3,000 s).
     python kaggle_run.py push prismu-gpu-36m-cap-k2tail exp_lm.py $COMMON $B512 --models prismu --lr 0.0012 --d_model 640 \
       --layers 6 --d 384 --emb 192 --heads 12 --d_head 32 --dec_hidden 576 --K 2 --K_lo 1 --K_hi_prob 0.1 \
       --mlp 2.6667 --shift_key --solver picard --k_sweep 0,1,2 --epi 512 --layer_kw '{"precond": "cap"}' --seed 0 ;;
  15) # long context 4,096 vs the SSM class on GPU (fla kernels), 10M, same budget as 9: Mamba-2 (10.48M; d 384 so expand·d divides the 64-wide heads) and GDN (10.3M)
     B4K="--block 4096 --batch_size 1 --eval_bs 1"
     python kaggle_run.py push mamba2-gpu-ctx4k exp_lm.py $COMMON $B4K --models mamba2 --lr 0.002 \
       --m2_d 384 --m2_layers 11 --m2_state 64 --seed 0
     python kaggle_run.py push gdn-gpu-ctx4k exp_lm.py $COMMON $B4K --models gdn_mlp --lr 0.002 \
       --d_model 384 --layers 9 --heads 12 --d_head 32 --seed 0 ;;
  *) echo "usage: $0 1|2|3|4|5|6|7|8"; exit 1 ;;
esac
