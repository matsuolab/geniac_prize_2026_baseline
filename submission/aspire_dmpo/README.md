# ASPIRE DMPO の提出 image

ベースラインの adapter(Qwen3.8-27B + DMPO LoRA)を、評価の gateway につなぐ提出 image の作り方である。
親の [submission/](../) が CaP-Agent0 に baseline の skill を足す image であるのに対し、こちらは v0.1 の評価と同じ
prompt・skill library・model server で adapter を動かす。

## v0.2(このフォルダ)

v0.1 を、[geniac_prize_2026_code](https://github.com/matsuolab/geniac_prize_2026_code) の main `6dc06c8` に載せ替えた版。
gateway との接続が切れたレーンを繋ぎ直す client(同 PR #56)が入る。model・weights・prompt は v0.1 のままである。

- 土台: v0.1 の image。`/opt/venv-serve`(vLLM 0.26.0)、`capx/third_party`、chat template は v0.1 の物を使い、
  それ以外の `/workspace/capx` を main + `make_tree.py` に置き換える(`agent.def` の冒頭に、どれがどこから来るかを書いた)
- v0.1 から変えた所(ハーネスだけ):
  - model server と知覚・IK の server は、TCP のポートではなく `CAPX_SOCKET_DIR` の Unix socket で待ち受ける
    (`vdm.sock`、`code.sock`、`molmo.sock`、`sam3.sock`、`graspnet.sock`、`pyroki.sock`)
  - `runner.yaml` を main の schema に合わせた(`gateway_host`・`gateway_port` を外し、URL を `http+unix://` にした)
  - BEHAVIOR の同時実行を 4 までにした(`simulator_lanes`)。v0.1 は最大 8 で、待ちになった試行が無効になった
  - コード生成の server を v0.1b と同じ大きさにした(GPU memory 0.30 → 0.48、同時に処理する要求 8 → 32、Molmo は 0.28 → 0.12)。v0.1 の設定では、Robosuite の ensemble の要求がこの server に溜まり、時間の上限に当たっていた
  - task_map の 7 行は v0.1 と同じ。main の runner は v0.1 と同じく task_id の完全一致で選ぶので、task_id に変種の名前が
    付く pack(`cube_stack__object_position_shift` など)では、v0.1 と同じく gateway の指示文の config で動く
  - v0.1 が足していた `VLM_MODELS` の 2 行と `reasoning_effort` は外した。main では trial がどちらも読まず、
    `reasoning_effort` は v0.1 でも GPT 系にしか送られていなかった
- 変えていない所: LoRA とその名前 `dmpo-all`、生成の設定(temperature 1.0、max_tokens 12288、ensemble は Robosuite だけ)、
  LIBERO の skill library、全 task config の prompt。`checks/prompts.py` で 11 の config の最初の request
  (system と user の message 全体)が v0.1 の image と一致することを確かめた

### main で変わったエージェントの動き

model への request は v0.1 と同じだが、main の CaP-X が v0.1 の CaP-X(cap-x-geniac `e572268`)から変えた次の点は、
そのまま入る。v0.1 と v0.2 の結果を比べる時の参考に書く。

| 何が | v0.1 | v0.2(main) |
| --- | --- | --- |
| 返答からコードを取り出す | 最初の `` ```python `` から最後の `` ``` `` まで | 最初のコードブロックだけ |
| REGENERATE / FINISH の判定 | 返答のどこかに REGENERATE があれば作り直し | 行頭の語で決める(どちらも無ければ FINISH) |
| parallel ensemble(Robosuite) | 全候補で統合 | token の上限で切れた候補を除く。票は行頭の語で数える。統合に失敗したら候補の 1 つを使う |
| episode が終わった後 | 判定の問い合わせを続ける | すぐ止める(点は同じ、LLM の呼び出しが減る) |
| SAM3 の server が失敗した時 | 「何も見つからない」として続ける | 例外になる |
| 両腕の観測 | `robot0_robotview` が無い | shim が agentview の別名として足す。関節の指令を可動域に収める |
| BEHAVIOR の `navigate_to_pose` | 5 点を試し、どれかで True | 100/75/50/25% を試し、届かなければ False。説明文(prompt に入る)も変わった |
| model server への再試行 | 404/500/502/503/504 を約 240 秒おきに無限に | 429/502/503/504 と接続の失敗を、1800 秒まで |
| 無効になった試行、切れた接続 | reset の env_crash を 1 回だけやり直す | worklist に戻して最大 2 回。切れたレーンは繋ぎ直す(PR #56)。最後に `finish()` |

## 作り方

計算ノードのジョブの中で:

```bash
bash submission/aspire_dmpo/build.sh <capx tree> <ASPIRE tree> <v0.1 .sif> <output .sif>
```

- `<capx tree>`: geniac_prize_2026_code `6dc06c8` の export(`git archive`)
- `<ASPIRE tree>`: `patches/aspire/setup.sh` が作る ASPIRE(LIBERO の skill library をここから取る)
- `<v0.1 .sif>`: 下の v0.1 の image

image の中で、`runner.yaml` と全 task config が main の schema で読めること、使う API がすべて登録されていること、
chat template と vLLM の版が v0.1 と同じことを確かめる(`agent.def` の `%post`)。

## 確かめ方(`checks/`)

- `prompts.py`: image の中で各 task config の最初の request を JSON に出す。v0.1 と v0.2 の image で出して比べる
- `smoke_inner.sh`: GPU 1 枚で entrypoint を server が立つ所まで動かし、3 つの server に socket 越しに 1 回ずつ聞く

## v0.1

- 評価チームの test 提出に使った版(submission_id `aspire-v01-dmpo`)。image の sha256 は
  `9472d0553fb1ff3c8fe26f227d6f8342e748c4535efe94dd6512fc379f3541ab`
- 土台: 評価チームの CaP-Agent0 参照 image(2026-10-15)。`/workspace/capx` を差し替え、`/opt/venv-serve` を
  `serve-requirements.txt` で作り直した
- `/workspace/capx` の中身: コンペの CaP-X(cap-x-geniac `e572268`)に v0.1 の `make_tree.py` を当てた物
  - LIBERO の skill library(`libero_reduced.py`、`libero_reduced_skill_library.py`): ASPIRE f4c8939 に
    `patches/aspire/aspire-f4c8939-local-changes.patch` を当てた物
  - task config: `configs/capx/aspire/` から作る。7 つの Robosuite task は学習時の goal 文のまま、ほかは gateway の指示文
  - runner: scene 説明(VDM)の server を別にし、Robosuite だけ parallel ensemble を使う
- model server: Qwen3.8-27B を 2 つ(VDM は thinking あり、コード生成は thinking なし + LoRA `dmpo-all`)と Molmo2-8B。
  chat template は `geniac-baseline template` で作る物(sha256 `e1960ce0…`)
- v0.1 の作り方は、このフォルダの最初の commit にある
