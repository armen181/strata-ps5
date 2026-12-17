# Qwen4-35B-A3B on the PS5: engine patch, configuration, scripts, tests

| Path | What | Guide |
| --- | --- | --- |
| `ps5-qwen4-strata-v0229.patch` | all engine and server changes; `git apply` on Strata v0.2.29 (`3f72fa282604`) | [05](../docs/05-engine.md) |
| `config/q4-default.json` | the server configuration (copy to `/data/build/q4/ps5/`) | [07](../docs/07-service.md) |
| `config/q4-q4ks.json`, `q4-iq2s.json` | the same for the larger and the smaller model size | [06](../docs/06-model.md#another-model-size) |
| `scripts/build-engine.sh`, `build-vision.sh`, `strata-vision-hip-ps5` | build the engine and the picture reader; the reader's wrapper | [05](../docs/05-engine.md) |
| `scripts/get-model.sh`, `prepare-model.sh`, `mtp_requant.py`, `make-profile.py` | download and convert the model, make the drafter | [06](../docs/06-model.md) |
| `model/profile-strp-perbyte.bin`, `-q4ks.bin`, `-iq2s.bin` | which experts start in GPU memory | [06](../docs/06-model.md) |
| `scripts/q4serve.sh` | start / stop / status of the server | [07](../docs/07-service.md) |
| `tests/q4http_bench.py` | answer speed through the API | [08](../docs/08-tests.md) |
| `tests/needle-guard.sh`, `q4needle.py` | a 250K-token needle test with a RAM guard | [08](../docs/08-tests.md) |
| `tests/pic_test.py`, `text_test.py`, `vision-test.sh` | pictures and text through the API; the reader alone | [08](../docs/08-tests.md) |
| `tests/validate.sh`, `seqtest.sh` | everything in one run; repeatable answers from a fresh server | [08](../docs/08-tests.md) |
| `tests/soak.py` | random mixed use for an hour: does the server stay up | [08](../docs/08-tests.md) |
| `tests/repeatcheck.py` | one prompt many times: every result must be bit-identical | [08](../docs/08-tests.md) |
| `tests/exact/` | the exact-output proof (`exact-check.sh`) | [08](../docs/08-tests.md) |
| `tests/quality/` | the teacher-forced quality proof | [08](../docs/08-tests.md) |
| `notes/` | the lab notes: how the setup was reached, with all measurements | - |
