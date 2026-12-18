# ASPIRE DMPO の提出 image

ベースラインの adapter(Qwen3.8-27B + DMPO LoRA)を、評価の gateway につなぐ提出 image の作り方である。
親の [submission/](../) が CaP-Agent0 に baseline の skill を足す image であるのに対し、こちらは v0.1 の評価と同じ
prompt・skill library・model server で adapter を動かす。

## v0.1

- 評価チームの test 提出に使った版(submission_id `aspire-v01-dmpo`)。image の sha256 は
  `9472d0553fb1ff3c8fe26f227d6f8342e748c4535efe94dd6512fc379f3541ab`
- 土台: 評価チームの CaP-Agent0 参照 image(2026-10-15)。`/workspace/capx` を差し替え、`/opt/venv-serve` を作り直す
- `/workspace/capx` の中身: コンペの CaP-X(cap-x-geniac `e572268`)に `make_tree.py` を当てた物
  - LIBERO の skill library(`libero_reduced.py`、`libero_reduced_skill_library.py`): ASPIRE f4c8939 に
    `patches/aspire/aspire-f4c8939-local-changes.patch` を当てた物
  - task config: `configs/capx/aspire/` から作る。7 つの Robosuite task は学習時の goal 文のまま、ほかは gateway の指示文
  - runner: scene 説明(VDM)の server を別にし、Robosuite だけ parallel ensemble を使う
- model server(`entrypoint.sh`): Qwen3.8-27B を 2 つ(VDM は thinking あり、コード生成は thinking なし + LoRA
  `dmpo-all`)と Molmo2-8B。chat template は `geniac-baseline template` で作る物(sha256 `e1960ce0…`)
- 作り方: `build.sh`(引数は script の冒頭)
