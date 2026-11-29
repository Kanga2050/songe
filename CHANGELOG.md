# Changelog

What changed in each release of Songe, from the pull requests merged into
`main`. Numbers are pull requests. Versions are on
[PyPI](https://pypi.org/project/songe/#history); tags are `v<version>`.

## Unreleased (since 0.1.0a15)

### New
- Codex CLI: Songe serves the Responses API (`/v1/responses`) (#284).
- GGUF models: when the file's architecture cannot be trained, Songe can
  download the original weights it names and train from those
  (`songe models MODEL download`) (#274); an architecture nothing can train
  says so and keeps its notes (#278).
- Deep Dream report: per habit, answers that followed it before and after,
  notes that left the prompt, and why a strength was refused, on the page and
  in `songe status` (#287); with every Dream's drift from the original
  against its limit (#315).
- Training: Qwen3.8-Flash-Next on a 32 GB card, experts packed to 4 bits in
  host RAM (#289); Inkling-2 Deep Dreams train (#239, #246); FP8 checkpoints
  load as stored (#280).
- Opt-in cloud model settings, off by default: `songe cloud on|off|status|test`,
  redacted and budgeted (#185). No Dream step calls it yet.
- Agents: Aider (#92) and Continue (#282) in `songe init`; llama-swap as a
  llama.cpp source (#83).
- `songe doctor` warns when a GPU has no PyTorch, and when llama.cpp needs a
  `llama-server` that is not installed (#312); `songe sleep` says why nothing
  can train (#316).
- `songe status --training`: the resolved Deep Dream settings and where they
  come from (#127, #129).
- Recordings: repeated parts stored once, kept under 2 GB, deleting only what
  was learned from (#101, #102).

### Learning
- Reading: notes only from what the user wrote (#295); a wish said once, said
  about one kind of thing, or limited to now is handled as such (#177, #234,
  #253); a newer wish retires the note it changes (#162, #254); a chat
  client's own requests (Open WebUI tasks, SillyTavern summaries) are not the
  user (#308); a tool's results and failed commands are read (#134, #154).
- Quick Dream: notes in the user's own words, ten sentences at most (#147,
  #149); the request at hand wins over a note (#161); a new chat gets the
  current notes (#242).
- Practice: scenes use the agent's own tool names (#247); plain chats practise
  new requests of the same kind (#151); a rejected Dream's scenes are trained
  again with the next ones (#153).
- Training: one lesson counts once, whatever its length or number of scenes
  (#137); a sample whose recompute differs is passed over, not the Dream
  (#235).
- Check: each answer judged on its own against the user's feedback (#178);
  the candidate judged as the user would be served (#190); an undecided judge
  is a tie (#119, #182); a note leaves the prompt only when the new version
  follows it without the note (#189); drift and agreement measured beside the
  verdict (#122, #138, #139); several times faster (#109, #117).

### Machines and model servers
- Memory: the guard, PSI and page-cache readings on Linux, Windows commit
  charge, unified-memory GPUs (GB10, Jetson) (#112, #113, #221, #244, #259,
  #260, #265, #268, #302).
- Lower peaks: GGUF to bf16 and LoRA merges one tensor at a time (#293, #298,
  #299); 4-bit training no longer fails on the head's chunks (#291).
- llama.cpp: no 502 for requests right after a Dream (#237); wait for
  llama-server to release memory (#290). vLLM: Songe's own endpoint for the
  first trained version (#172). Ollama: background work never loads a model
  (#225).
- Windows: Task Scheduler launcher, long paths, a coarse clock (#158, #165,
  #212, #214).

### Page and terminal
- Terse lines, every word from `wording.json` (#248, #249, #250); a model
  that cannot learn says so once (#208, #213); waits for idle time, disk,
  memory or tool results say so (#192, #210, #228, #251).
- A model server's failure is explained in the 502 the agent gets (#229).

### Docs
- README: LoRA and the whole pipeline first (#321); installing on an NVIDIA
  or AMD GPU, and `llama-server` for llama.cpp (#330).
- New: how the check judges (`docs/CHECK.md`, #319), a FAQ (`docs/FAQ.md`,
  #320), one lesson followed through a real run (`docs/EXAMPLE.md`, #326),
  measured memory per card and what is tested (`docs/HARDWARE.md`, #327).

### Fixes
- Streamed answers are no longer cut at U+2028, U+2029 or U+0085 (#303).
- Scheduler: a failed probe is recorded as one; a tick that waited for the
  lock does not finish a child already finished (#304, #305).
- A long tool call in the hindsight no longer cuts off the user's reply
  (#306).
- Tests: the PyTorch gradient checks allow float32 rounding (#310, #328,
  #332).

## 0.1.0a15 (2026-11-22)

- Train a 27B on a 32 GB GPU: frozen weights kept small, offloaded to host
  RAM (#42); Inkling-2-Mini on a 32 GB GPU with its NVFP4/MXFP8 experts
  packed (#44); long conversations on Inkling-2 (#55).
- Init picks a model this machine can train, or leaves auto-dream off (#97);
  agent-facing names, why a model is missing, nothing written before yes
  (#98).
- Dashboard: what this machine can train and each model's training window
  (#56); responsive with long sessions (#94).
- Reading long agent sessions faster (#96); each lesson practised once, the
  task prompt not read as a correction (#95).
- Ollama: tags made with `ollama create` found (#50), context of each loaded
  model told to agents (#49), told apart from servers sharing `/api/version`
  (#77). LM Studio loads a model with room for the agent's prompt (#80).
- Memory: held stops and swap room said and kept (#87, #88); no measuring,
  training or swap while a Dream is still reading (#84).
- Fixes: GGUF LoRA export for text-only Qwen3.5 (#43), 4-bit loading for
  Qwen2.5-style models (#76), a Deep Dream resumed after a restart (#89, #91).
- CI: real llama.cpp and Ollama smoke tests, Python 3.13 to 3.15 (#54, #75).

## 0.1.0a14 (2026-11-21)

- Rollback in sight, and undo for Quick Dreams (#6).
- Init shows every model, and opencode keeps its own model (#5); says plainly
  that a `songe/` model must be picked (#21).
- Requests no version claims go to the user's own server (#16).
- Init and uninstall on Linux without a systemd user manager (#18).
- llama.cpp: agents get the context llama-server really runs with (#28).
- Doctor: single-file model sizes, agents without a Songe provider (#30, #33).
- GPU load shown while a Dream runs (#7).
- Release check: one real Deep Dream on a GPU before publishing (#23); install
  smoke test and dashboard check on every pull request (#22).
- README, roadmap, CONTRIBUTING and the community testing board (#1, #2, #3,
  #14, #20).

## 0.1.0a13 (2026-11-20)

- First public release: the proxy, recordings, Quick and Deep Dreams,
  `songe init`, the dashboard, macOS, Linux and Windows.
