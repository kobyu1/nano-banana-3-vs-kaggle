#!/usr/bin/env bash
# Runs the protocol of REPORT.md section 3.4 from start to finish.
# Every step is resumable: images that already have a prediction are skipped.
#
#   scripts/run_protocol.sh smoke   # 3 Nano Banana 3 calls, then stop and look at the pictures
#   scripts/run_protocol.sh nb3     # sweep, stage 1 full run, stage 2 run
#   scripts/run_protocol.sh sam3    # SAM 3 on both splits (about 14 s per image on 4 CPU cores)
#   scripts/run_protocol.sh report  # rewrite REPORT.md section 5 and RESULTS_stage2.md
#   scripts/run_protocol.sh all     # nb3, sam3, report
set -euo pipefail
cd "$(dirname "$0")/.."
# Where a network proxy injects the real key, the SDK still needs a placeholder to start.
export GEMINI_API_KEY="${GEMINI_API_KEY:-injected-by-proxy}"
cli() { python -m nb3bench.cli "$@"; }

data() {
  cli download --split stage1_test
  cli download --split stage2
  cli predict --model classical --split stage1_test >/dev/null
  cli predict --model classical --split stage2 >/dev/null
}

smoke() {
  data
  cli predict --model nb3 --split stage1_test --limit 3 --tag nb3_1k
  cli overlay --split stage1_test --model nb3_1k --n 3
  echo "Inspect runs/stage1_test/nb3_1k/raw and overlay before spending more."
}

sweep() {  # one factor at a time, first 10 images; nb3_1k is the pre-registered default
  cli predict --model nb3 --split stage1_test --limit 10 --tag nb3_1k
  cli predict --model nb3 --split stage1_test --limit 10 --tag nb3_2k     --image-size 2K
  cli predict --model nb3 --split stage1_test --limit 10 --tag nb3_medium --thinking medium
  cli predict --model nb3 --split stage1_test --limit 10 --tag nb3_up2048 --upscale 2048
}

flags_for() {
  case "$1" in
    nb3_2k) echo "--image-size 2K" ;;
    nb3_medium) echo "--thinking medium" ;;
    nb3_up2048) echo "--upscale 2048" ;;
    *) echo "" ;;
  esac
}

nb3() {
  data
  sweep
  best=$(PYTHONPATH=. python scripts/pick_best.py stage1_test nb3_1k nb3_2k nb3_medium nb3_up2048)
  echo "$best" > runs/stage1_test/chosen_setting.txt
  echo "chosen setting: $best"
  # shellcheck disable=SC2046
  cli predict --model nb3 --split stage1_test --tag nb3_1k              # default, all 65 images
  if [ "$best" != nb3_1k ]; then
    cli predict --model nb3 --split stage1_test --tag "$best" $(flags_for "$best")
  fi
  # `nb3` is the run the report treats as main: a copy of the chosen setting.
  rm -rf runs/stage1_test/nb3 && cp -r "runs/stage1_test/$best" runs/stage1_test/nb3
  cli predict --model nb3 --split stage2 --tag nb3 $(flags_for "$best")
}

sam3() {
  data
  cli predict --model sam3 --split stage1_test
  cli predict --model sam3 --split stage2
}

report() {
  cli report --split stage1_test --main nb3 --baseline sam3 \
      --compare nb3_2k:nb3_1k --compare nb3_up2048:nb3_1k
  cli report --split stage2 --main nb3 --baseline sam3 --out RESULTS_stage2.md
}

case "${1:-}" in
  smoke) smoke ;;
  nb3) nb3 ;;
  sam3) sam3 ;;
  report) report ;;
  all) nb3; sam3; report ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
