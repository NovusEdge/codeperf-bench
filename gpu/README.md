# GPU session S1

One Verda spot box runs all 11 models. The owner creates and deletes the box; agents never run
`vbox.py up` or `down`.

1. Check capacity and balance: `uv run --with verda python gpu/vbox.py avail`, and the Verda
   balance page (promo credit only, never a card).
2. Create the box: `uv run --with verda python gpu/vbox.py up SSH_KEY_ID` (RTX PRO 6000, 96 GB,
   250 GB OS volume). `vbox.py keys` lists key ids.
3. Copy the code: `git archive HEAD | ssh ubuntu@IP 'mkdir -p codeperf && tar -x -C codeperf'`.
   The bundle holds stripped sources, so it goes from the store to the box and never through the
   laptop. Order: push the labels table (`python -m codeperf.bundle push-labels --store S`),
   dispatch `bundle.yml`, then on the box, with a read-only HF token in `HF_TOKEN`:
   `uv run python -m codeperf.bundle pull --store S --out bundle` (writes `views.parquet`,
   `labels.parquet`, `bundle_meta.parquet` as `gpu/jobs_s1.yaml` expects). On the laptop,
   `python -m codeperf.bundle pull --store S --out $CODEPERF_HOME --meta-only` then
   `python -m codeperf.gates preflight --bundle-meta $CODEPERF_HOME/bundle_meta.parquet` must pass
   before the box is created. The bundle job also fails if a template has an answer option with no
   single-token spelling in some model's tokenizer.
4. In tmux on the box: `cd codeperf && bash gpu/session.sh gpu/jobs_s1.yaml --smoke` first. It
   serves qwen4-35b-a3b, scores 5 dev pairs and stops on any unparsed row or all-0.5 output.
5. Then `bash gpu/session.sh gpu/jobs_s1.yaml`. After a spot reclaim, rerun the same command.
   The session counts its box hours in `results/s1/timings.json` (`_session`); when the next step
   would pass `cap_hours`, probe steps are skipped and any other step stops the session. The
   server runs with `--logprobs-mode processed_logprobs`; if v0.35.0 rejects the flag, the smoke
   run fails at server start (check `vllm serve --help` in the image).
6. Copy `results/s1/` back, then run `uv run --with verda python gpu/vbox.py down` at once.

Preview without a GPU: `uv run python -m codeperf.gpu_session gpu/jobs_s1.yaml --dry-run`
prints the job order and the projected hours against the 4 h cap.

## Job contracts owned by other tasks

`tag`, `fresh_write` and `probe_extract` shell out to the CLIs below (a test parses the
session's argv with each CLI's own parser):

- `python -m codeperf.tag --views F --base-url U --model NAME --tokenizer DIR --answer-prefix S --out FILE.parquet`
- `python -m codeperf.fresh.assemble --base-url U --model NAME --n-problems N --seed 0|1 --out FILE.jsonl`
  (`{fresh_write: {half: first|second, n_problems: N}}`; the half sets the seed, N defaults to 60)
- `python -m codeperf.probe extract --model DIR --views F --answer-prefix S --out FILE.npz` (vLLM is stopped first)

Results land in `results/s1/` as `scores/`, `tags/`, `fresh/`, `probe/`, `frozen.yaml` and
`timings.json`; `codeperf.gates.load_pilot` reads them from there once copied under CODEPERF_HOME.

## Models

`config/models.yaml` holds repo ids, sizes and vLLM flags. gpt-oss models are limited to the
`ab` and `digit` templates: `build_prompt` puts the `native` prefill before `answer_prefix`,
which would place it ahead of the harmony `final` channel opener.
