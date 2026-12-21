set -e
export LD_LIBRARY_PATH=/work/.build/bin-prism
N=$1; O=/work/.tmp/baseline_unsloth
/work/.build/bin-prism/llama-perplexity -m /work/models/unsloth/Qwen3.5-2B-$N.gguf -f /work/data/wikitext-2-raw/wiki.test.raw -c 512 -b 128 -ub 128 --chunks 64 -ngl 0 -lm none -fa on -t 8 --kl-divergence-base $O/base.kld --kl-divergence > $O/log_${N,,}_unsloth.txt 2>&1
python3 $O/calibrate_noise.py $O/log_${N,,}_unsloth.txt | tee $O/calibrate_${N,,}_unsloth_out.txt
