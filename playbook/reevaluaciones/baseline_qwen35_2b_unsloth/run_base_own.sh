set -e
export LD_LIBRARY_PATH=/work/.build/bin-prism
B=/work/.build/bin-prism; O=/work/.tmp/baseline_unsloth
C="-f /work/data/wikitext-2-raw/wiki.test.raw -c 512 -b 128 -ub 128 --chunks 64 -ngl 0 -lm none -fa on -t 8"
BF=/work/models/unsloth/Qwen3.5-2B-BF16.gguf
rm -f $O/base.kld
$B/llama-perplexity -m $BF $C --kl-divergence-base $O/base.kld > $O/log_base.txt 2>&1
$B/llama-quantize $BF /work/models/Qwen3.5-2B-Q4_0-own.gguf Q4_0 8 > $O/quantize_own_q4_0.txt 2>&1
$B/llama-perplexity -m /work/models/Qwen3.5-2B-Q4_0-own.gguf $C --kl-divergence-base $O/base.kld --kl-divergence > $O/log_q4_0_own.txt 2>&1
python3 $O/calibrate_noise.py $O/log_q4_0_own.txt | tee $O/calibrate_q4_0_own_out.txt
