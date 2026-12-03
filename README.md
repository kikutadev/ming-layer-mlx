# Ming Layer MLX
Ming-Image-0.2-Design-LayerをApple Silicon上でネイティブMLX推論する実装。実制作で使用できるRGBAレイヤー分離・遮蔽補完・矩形指定抽出の範囲を検証し、品質と速度・メモリ効率の限界を追求する。

- [事例ギャラリー](https://ming-case-gallery.living-illustration.pages.dev/)
- [検証計画・掲載基準](research/gallery/PLAN.md)
- [全70用途の個別検証状況](research/gallery/case-matrix.tsv)

512/1024のネイティブ実推論、最大9層のキャラクター実生成を確認済み。省メモリBF16経路を比較基準とし、精度・高速化の採否は実画像と計測で判断する。全用途・高解像度多層・混合精度の品質と速度は継続検証中。CUDA/ComfyUI不要。モデル重みはGit外に保存。

以下は移植・最適化の実験記録。各節の残課題や現状は記録時点のもの。

## 初期移植の実績
- 公式コード `inclusionAI/Ming-Image` revision `041945f5c36d20cbf0fc6debc0a810a747e19644` を research/upstream にクローン。
- 公式 Layer checkpoint revision `8cee63bf56703672f8a3a3b0a92fb34b9424d1ec` の設定と実VAEを取得。
- 既存T2I MLX実装 `amarck/Ming-Image-0.2-Design-MLX` revision `167212531758b9eabe443fdddc548c11d2281e22` を参照・MITコードを利用。
- 多層DiT: F/H/W順のpatchify・RoPE、学習済みpadding、参照latentの末尾連結、生成フレームの切り出し。CFGは公式の pos + cfg*(pos-neg)、メモリ節約の逐次CFG。初期フレームを除外。
- 公式RGBA VAE: single-frame encoder/decoderの重みを厳密ロード、実画像を512x512にリサイズして往復。結果は research/vae-smoke.json（分解品質の検証ではない）。
- 小型乱数モデルのテスト3件成功。実DiT・MLLM重み未ロード。まだ画像からRGBAレイヤーを生成するCLIはない。

## 初期移植時の残課題（履歴）
1. BailingMM2のvision tower・画像トークン挿入・位置ID・connectorを移植し、公式の画像入力と照合。T2I移植のtext-only encoderだけでは不十分。
2. safetensors indexに従うコンポーネント別・シャード別変換を実装。原本と変換済み全量を同時保管しない。MLLMとDiTの量子化を別々に評価し、BF16の品質を基準にする。
3. 実DiTで512 bucket・2〜3層、逐次CFG、各段階のメモリ解放を検証。次いで公式rigging 11層とbbox 6層。1024は実測を見て拡張。
4. オクルージョン順のRGBA合成とパーツ単独の見た目・隠れ領域・アルファ境界を確認。速度、ピークメモリ、元画像の再構成と個別パーツの品質を記録。

検証コマンド: 既存MLX Python環境から `python -m pytest -q tests`。必要パッケージは mlx, numpy, pillow, pytest。

## 成果物の受入条件（2026-12-03）
Ming-Image-0.2-Design-Layerの実推論を主役にする。既存 living-illustration のego原画を入力に、生成されたRGBAレイヤーの遮蔽順・隠れ領域・合成・可動範囲を確認し、価値のあるパーツ編集またはリアルタイムアニメーションを公開プレビューに統合する。SAM3/LaMaのみの作品を完成と数えない。
通常DesignとLayerの公式MLLMの7シャードのSHA-256が一致。既存の通常Design MLXのQ8 MLLMを再利用可能（Layer固有のtokenizer、connector、MLP、DiTを別途使用）。Visionは公式重みから取得しネイティブ移植する。変換時は必要なバイト範囲のみ取得・分割処理し、メモリを段階解放。Q8の品質は別途比較が必要。

## 実重みの統合（2026-12-03）
- 公式LayerのVision（projector込み394テンソル）を必要範囲だけ取得・再梱包。公式PyTorchの前処理と完全一致、FP32実重みの小グリッド比較 MAE 8.24e-8、平均cosine 1.0。原画551画像トークンをBF16で処理。
- 通常Designと同一のMLLMをQ8、Layer専用connector/MLPをBF16、Layer専用DiTをBF16で使用。DiTの変換キー521件を公式indexと厳密一致、実重み16テンソルを公式から範囲取得してBF16完全一致確認（全テンソルの数値照合ではない）。
- 画像前処理、位置ID、Vision、MLLM、connector、参照画像VAE、DiT、RGBA復号を段階実行。Vision 1.02秒 / 1.55 GiB、MLLM 8.40秒 / 16.39 GiB、connector 0.86秒 / 5.73 GiB（ロード込み、MLXの各段階ピーク）。Q8 MLLMの全体出力パリティは未検証。
- 依存: mlx, numpy, Pillow, tokenizers。実行時にtorchは不要。pytest 6件成功。
- 重み取得: `python -m ming_layer.download_weights`（manifest内の全ファイルをSHA-256検証）、`python -m ming_layer.fetch_subset mllm weights/vision.safetensors vision. linear_proj.`（公式のindexに従って範囲取得）。VAEは公式Layerの `vae/diffusion_pytorch_model.safetensors` を `weights/vae.safetensors` として保存。
- 実行: `python -m ming_layer.pipeline --image ../living-illustration/assets/original.png --prompt-file research/prompts/cafe-3.txt --layers 3 --resolution 512 --steps 12 --cfg 2 --seed 42 --out outputs/cafe-3-reproduction`。出力先は新規ディレクトリに限定。conditionsの再利用は入力とプロンプトの一致を検証する。

### 3層の実生成結果
512 bucket（608×416）、12 steps、CFG 2.0、seed 42でego原画の前髪・人物・背景の3層RGBA生成に成功。DiTロード1.81秒、デノイズ約302.8秒、復号0.98秒、conditionsから306.22秒。DiTピーク12.23 GiB、復号2.06 GiB。入力原画のリサイズとの合成RGB MAE 7.07/255。前髪の裏の額・眉、人物背後の背景を実生成。背景の細部はぼけ・再生成差が残る。公開プレビュー https://living-illustration.pages.dev/ming/ に実出力だけで動作・独立編集・PNG出力を統合。詳細は research/cafe-3-result.json。
現時点で実生成済みはカフェ1作例。1024、11層、bbox、複数シーン、量子化比較は未完了。

### 次の成果物: 編集可能な表情リグ
原画の頭部を高密度に使う正方形に近いクロップで、前髪・眉・両目・口・顔と首・残りの背景/衣装の6層をMingで直接生成する。全景3層版は保持。目・口・眉の個別表示/操作と、隠れた肌の補完を目視で確認し、表情の制御と編集用RGBA/ORAを公開プレビューへ統合する。クロップは原画の顔に対する実効解像度を優先した判断。1024全景とは別の検証である。生成が破綻した場合は公開せず、使える既存3層の編集機能を改善する。
- 顔アップ6層実生成完了：512×512、12 steps、CFG 2、seed42、全工程566.4秒、LLMピーク16.41 GiB、DiTピーク12.59 GiB。髪/眉/両目/口/顔と首は使用可能、背景に残留頭部あり。旧3層から衣装と背景を再構成した7層リグを https://35442e95.living-illustration.pages.dev/ming/?scene=face に公開。生6層は ?scene=face-raw で確認可能。実生成出力の5層は完全同一。1024ネイティブ全景と他の原画のMing分解は未完了。

### 温室: 奥行きのあるイラストへの応用
別のego原画を入力し、最前景の花・葉、人物、温室全景の3層を実生成する。完成条件は最前景に隠れた衣装と人物背後の環境が独立編集可能で、奥行きに応じた視差のあるインタラクティブ作品に使えること。過去のカフェと同じ512/12step/CFG2で比較し、出力の品質を確認してから採用。背景の失敗は隠さず、生出力を保持する。

### 最適化の再優先
顔の輪郭・目の画質が受入水準に達していないため、作例追加より1024ネイティブ推論を実用にする速度/メモリ最適化を優先。まず条件refinerのステップ間再利用を同一実重み・同一入力で検証。CFGバッチ化、量子化、Metalカーネル、1024実生成は数値精度・実測と実画像品質で採否を決める。
- 2026-12-03: 文脈refinerは時刻・ノイズに依存しないためCFG正負別に初回だけ計算する。7件のテスト成功（3ステップの小型モデルで完全一致）。カフェ実重み、608×416/3層/CFG2、12-step schedule初回の単一ステップを同一プロセスで比較: warmup 40.18秒、従来39.15秒/12.228GiB、キャッシュ30.24秒/12.236GiB、準備0.338秒、出力完全一致。CFGバッチ26.34秒/12.900GiB、速度出力MAE 0.02330、max 0.54297、非完全一致。キャッシュ準備自体が短いため速度差の全てをキャッシュ効果と解釈しない。反復/順序を変えた測定と12ステップ全体比較が必要。バッチは画質未検証につき既定にしない。ベンチの正本は research/dit-step-bench.json と research/bench_dit.py。
- 次の最適化: attention/FFN・同期回数のプロファイル、CFGバッチの実画像比較、DiT Q8/Q6/Q4の品質・ピーク測定、1024 native分解。カフェの顔のRGB残差補正は移動時に毛束が残るため不採用。

### 性能限界の実測計画
M1 Max 32GB上で同一実重み・同一入力の比較を行い、速度だけでなく誤差、ピーク、全RGBA生成品質で採否を決める。大きなDiTのAttention/FFNを分離測定し、BF16/FP16、Q8/Q6/Q4、融合投影、同期頻度を比較。1024の全体推論が収まる構成を優先し、結果が不十分な方式は既定にしない。ベンチの測定はウォームアップ後、複数回の中央値と実行順を記録。

### M1 Max 32コアGPUでの実重み最適化（2026-12-03）
- CFG正負の画像refinerを1回だけ実行、文章refinerは全ステップ間で共有。QKVとFFN gate/upを融合する経路、CFGバッチ化、最終出力に不要なトークンの射影省略、GPU評価間隔の変更を実装。BF16逐次CFGを画質優先の既定とする。共有refinerの小型3ステップ出力は完全一致、融合投影は実重み第1ブロックで完全一致。全実重みのビット一致は未検証。
- 量子化: Q8/Q6/Q4 affine group64。重みは圧縮状態で保持し、長い画像列では一時復号してBF16 GEMMを使える。全BF16重みを先に評価せずブロックごとに変換するため、追加の量子化済みファイルは不要。ロード時ピーク/常駐量(GiB)はBF16 11.46/11.46、Q8 6.52/6.21、Q6 5.12/4.81、Q4 3.72/3.41。
- 実入力5984トークンの第1ブロック、ウォームアップ後4回交互測定の中央値: BF16 0.4193s、Q8直接 0.5209s / 一時復号0.4207s、Q6直接0.5347s / 一時復号0.4225s、Q4直接0.5252s / 一時復号0.4217s。この測定では圧縮重みの直接GEMMより一時復号が有利。全FP16化は非有限値のため不採用。
- カフェ3層、512 bucket、12step、CFG2、seed42の全生成: Q8一時復号・融合・CFGバッチ・共有refiner・最終射影省略で325.34s（条件生成後）、拡散ピーク8.43GiB（従来BF16 12.23GiB、31.1%減）。この実生成は遅延ロード変更前のためロード時ピーク11.65GiB、変更後のロード単体は6.52GiB。過去BF16 306.22sとは別時点の計測であり速度改善の証明ではない。髪/人物のalpha IoU 99.05%/99.87%、合成RGB MAE 1.00/255（BF16対比）。目視で大きな追加破綻なし。既存512の顔・背景のぼけは残る。Q6/Q4の全生成品質は未検証。
- 1024ネイティブbucket 1248×832、3出力層+捨てるフレーム+参照、21,312 joint tokens、BF16逐次CFGの12step scheduleの最初の1ステップが有限値で完走。正82.72s+負80.56s=163.29s、拡散ピーク13.86GiB、VAE参照エンコード1.48s/2.69GiB。12ステップ完了・復号・高解像度画質はまだ未確認。
- 実QKVのAttention単体: 512 BF16 0.1054s/FP16 0.0844s、1024 BF16 1.412s/FP16 1.164s。FP16は数値差あり、全層安全性未検証につき採用しない。query分割・force_fusedは完全一致したが明確な速度改善なし。計算量は1024の全30 joint blocks片CFGで概算435.6 TFLOP（投影・FFN・Attentionのみ）、512は80.0 TFLOP。
- MPS比較: 同じBF16実重み、同じカフェ第1 joint block入力、CPU fallback無効のPyTorch 2.10.0実装（公式ブロック数式を再実装）とMLXを3回交互計測。中央値MLX 0.4352s/MPS 0.7818s、1.80倍、相対RMSE 0.000738。公式PyTorchの全パイプライン比較ではない。MPS driver allocationはピークではないためMLXピークと比較しない。
- 省メモリ実行の再現オプション: `--dit-bits 8 --quant-execution dequant --fused-projections --cfg-batch --trim-output`。BF16既定を比較基準とし、品質最優先では量子化・CFGバッチを指定しない。全11件テスト成功。
- ベンチの詳細は `research/dit-{block-bench,fusion-bench,dequant-bench,load-bench,attention-512,attention-1024,mps-block,1024-first-step,q8-full-result,q8-full-compare}.json`。対応する研究スクリプトで再現可能。残りは1024の全12step実生成と顔パーツの品質、長列での混合精度Attentionの全ステップ安全性、Q6/Q4全生成の品質、全体速度の統制比較。顔の画質改善を省メモリ化と混同しない。

### 高解像度の速度改善
次は1024で実用的な生成時間と顔の境界品質を目指す。ゼロ幅のEuler更新の除去と最終joint blockの未使用query/FFN省略は数学的に等価な高速化として検証する。混合精度AttentionはQ/Kの範囲とVのオーバーフローを管理し、近似CFG再利用は実画像の独立レイヤー品質で採否を決める。従来BF16の同一入力を比較基準とし、採用していない近似は既定で無効にする。

### 演算削減と1024再推論の検証
- 標準12ステップの最後はsigma=0→0で有限値のEuler更新が恒等なので省略（11実評価）。既定で有効、`--keep-zero-step` で比較可能。最終joint blockの参照/文章query・FFNを省く `--trim-last-block` はopt-in。全key/valueへのAttentionは維持する。
- `--cfg-reuse 2` は初期2回・最後2回の有効ステップを必ずCFG正負で計算し、中間では前回のガイダンス差分だけを再利用。カフェ512/3層/12step/seed42、BF16重み・CFGバッチ・FP16 Attention・最終block省略・eval間隔2を組み合わせ272.24秒、13.61GiB、髪/人物alpha IoU 98.70%/99.86%、合成MAE0.95/255。
- `--block-cache-threshold .18 --block-cache-max-hits 1 --cfg-batch --fused-projections --trim-last-block --eval-interval 2` は第一joint blockを毎回実行し、第一block残差の相対L1変化量が閾値内なら残り29blockの残差を前回から再利用する。BF16重み/Attentionの同条件生成203.55秒、14.06GiB。step3,5,7,9がhit（1.69–1.73秒、full step26.31–28.31秒）。従来306.22秒から33.5%短縮だが別時点の測定。髪/人物alpha IoU 98.31%/99.83%、合成MAE1.00/255。目視で追加の大きな破綻なし。別原画/1024での品質一般化、厳密な全工程速度比較は未確認。近似cacheとCFG差分再利用は既定で無効。
- 混合精度: Q/KはRMSNorm重みでFP16範囲を評価、Vはhead単位にpower-of-two scaling。線形層は重み行と入力tokenをpower-of-twoで正規化し、L1境界からFP16出力が安全な範囲に収まるようMetal kernelでscaleを計算。FP32で元のscaleに戻してBF16出力。実重み第1blockの1024 (21312 tokens)、4回交互測定BF16 3.500s、AttentionのみFP16 3.333s、線形のみFP16 3.492s、両方3.203s。両方の相対RMSE0.000359。512では両方0.613s/BF16 0.598sで優位なし。FP16経路は既定で無効、`--fp16-attention --fp16-projections` で指定。量子化との併用は不可。
- 1024 warm start: 512出力のlatentをbicubicで拡大し、参照latentを1024でencode、sigma=.5714286から2回のDiT更新で1248×832の3層を生成。scaled FP16 projections/attention、逐次CFG。269.84秒、16.67GiB、VAE復号も完走。初期512生成を含む576.06秒。元の512出力にframe0がないため参照latentで代替した。以後の生成ではframe0も保存。原画との合成MAE9.52→17.59、顔crop10.33→15.74。顔、髪、衣装のぼけ/歪みを目視確認したため不採用。単なる拡大ではなく高解像度DiTを実行したが、初期noiseからの1024全生成とは別物。低解像度初期値の流用を品質向上の代替としない。
- 再現コード・実測: `research/dit-{fast512,residual512,refine1024}-{result,compare}.json`、`research/dit-scaled-precision-{512,1024}.json`。次の品質優先作業は1024で初期noiseから全有効ステップの分解、独立顔パーツ/毛束のQA。長列でのblock cacheは別原画の生成品質を確認してから適用する。
- FFN token chunking: `--ffn-chunk 2048`。1024実FFN入力21312 tokens、融合BF16線形、3回交互測定。追加MLXピーク（常駐分を除外）は無分割1.372GiB、2048分割0.305GiB、4096分割0.381GiB、8192分割0.586GiB。すべて出力bit一致。中央値0.706/0.695/0.696/0.704秒。2048分割で約77.8%削減し時間悪化なし。全モデルでのピークと生成時間は未計測。既定無効。詳細 research/dit-ffn-chunk-1024.json。
- 19件テスト成功。検証の一時QA画像は削除。高解像度warm-start候補は生成原本と再現情報のみ保持し、作品側へ公開しない。

### 1024ネイティブ品質基準
カフェの同一原画・条件・seed42・3層・公式1024 bucketで初期noiseから全11有効Euler更新を行う。BF16重み/attention/逐次CFGを基準にし、FFNの2048 token分割だけ許容（実入力でbit一致を確認済み）。近似cache、混合精度、低解像度warm-startなし。全RGBA、顔のnative crop、遮蔽補完、個別alphaを確認し、512の単純拡大と比較。高解像度の品質基準が得られるまで作品を置換しない。高速経路は同じ設定に対して評価する。

### 常駐重みと中間メモリの追加削減
- MLLM Q8を単一forwardの各層で遅延ロード/解放（20層・256 experts）。同一カフェ条件のLLMピーク16.391→1.093GiB、93.3%削減。28層のFP32 Connectorも各層だけBF16化し、5.734→0.360GiB。カフェと温室の2種類の実画像でcond/cond2ともbit一致。両方を既定に変更。比較用に `--no-stream-llm --no-stream-connector` を指定可能。MLX計測値でありOS全体のRSSではない。別時点・GPU並行負荷下の時間は速度比較に使わない。詳細 research/llm-streaming-compare.json。
- `--stream-dit` はBF16のjoint blockを1個ずつロードし、評価後に解放する。1024・実重みのロード時常駐量1.356GiB（従来11.46GiB）。正条件の全30ブロック完走時ピーク3.349GiB。負条件は同時GPU負荷によるMetal Impacting Interactivityで中断、CFG全体・最終RGBA・実重み全体のbit一致は未確認。正負を同一block内で別々に評価するlockstepも実装し、小型モデルで通常経路とのbit一致と1回のweight走査を確認。実重みlockstep未計測。既定無効。research/dit-stream1024-first-step.json に失敗を含む実測を記録。
- `--fused-projections --packed-qkv` は融合QKV出力からsplitの連続メモリコピーを省略し、Q/K正規化・RoPE・V転置を単一Metal kernelで処理する。21312×11520の合成投影出力（実norm重み）で3出力bit一致、追加ピーク0.762→0.457GiB（40.0%削減）。実1024第1 joint block入力でもbit一致、追加ピーク1.829→1.677GiB。全生成は未検証。 `--fused-mod-norm` の実block相対RMSE 0.00001105、bit一致せず追加peakも単独では減らなかったため既定無効。実1024本体と並行測定したため速度比較は無効。research/dit-packed-qkv-1024.json, research/dit-fused-block-1024.json。
- `--vae-tile-rows 128` は出力行ごとに必要な畳み込みhaloを保持し、残差ブロックごとに評価する実験経路。stride/paddingを変えた小型BF16 convはbit一致。実1024 VAEのメモリ/画質検証はGPU負荷を抑えるため未実施。既定無効。
- `--checkpoint-every 1` は潜在画像と完了stepをatomic safetensorsで更新する。`--resume-from <checkpoint> --out <new_dir>` で同一条件・scheduler・演算設定・実行コード・MLX版の一致を確認して再開する。小型モデルで中断なしとbit一致。近似cacheとwarm-startには未対応。
- 初期noiseからの1248×832/3層/12step設定BF16生成を開始。FFN 2048分割、近似cacheなし。初回148.57s/13.345GiB。全11有効step完了・RGBA品質は未確認。並行実験でGPU競合が生じたため、このrunの速度は統制比較に使わない。現在のrunはcheckpoint実装前に起動したため途中再開不可。生成の正本は outputs/cafe-3-bf16-native-1024-s42/result.json。完走してから顔cropと独立レイヤーを確認し、品質基準を決める。
- テスト27件成功（最終既定設定変更前）、変更後compileallとdiffチェック成功。次の計測はGPUを単独利用してstreamed CFG lockstep/通常の同一1024 step比較、VAEタイル実画像検証、ネイティブ全生成のQA。生成速度の新記録をメモリ削減から推測しない。

### 汎用性と計測の受入基準
単一のカフェ・seed42で最適化を一般化しない。公式の6層ポスター・6層bbox・11層rigging、既存カフェ/温室、RGBA入力を含む実画像で条件生成の全常駐/逐次を同一マシン・独立プロセス・逐次実行で比較。MLX active peakとmacOSのプロセスlifetime physical footprint、実ディスク読込量を区別する。条件出力はbit一致が採用基準。DiTは実画像・層数・解像度・seedを変え、基準BF16との実生成比較と第一ステップの厳密比較を区別。近似キャッシュは完成RGBAの目視と透過境界で採否判断。1024 native基準は既に完走済み、顔と個別レイヤーを比較して判定する。GPU負荷を重複させない。

### 条件生成の独立プロセス・7ケース再検証
公式素材3種（poster6層、bbox6層、rigging11層）、カフェ、温室、透明RGBA猫、写真風人物の7ケースで同一Q8重みの常駐と逐次を各2回（28実行）。順序を交互に反転し、同時GPUベンチなし、OSファイルキャッシュは消去しない。全条件テンソルのdtype/shape/FP32変換後のSHA256がケース内4回で一致。失敗なし。macOS kernel lifetime physical footprintの実測範囲は常駐16.511–16.627GiB、逐次1.679–1.753GiB。条件生成全工程の中央値9.342→5.601秒。LLM stage中央値6.791→2.891秒、Connectorは1.055→1.214秒。ディスク読込計上量中央値19.62→20.55GiBで、全weightの読込を省略したわけではない。冷キャッシュ性能、他Macでの性能、画像生成全体の高速化とは区別。research/encoder-matrix.json。
- Native 1024カフェBF16/3層/11有効更新が全完走、1248×832 RGBA、1879.47秒/DiT peak13.356GiB。512拡大より顔/髪/衣装が鮮明だが、隠れた背景はぼけ/ghost残存、原画とのRGB MAEも9.52→12.63。全面的な品質改善ではなく採用候補。research/dit-native1024-{result,compare}.json。
- VAE row tilingの実1024検証: 128行でカフェdecoder 4.613→2.296GiB、RGBA MAE0.128/255、encoder latent relative RMSE2.02%。透明RGBA猫decoder 4.664→2.317GiB、RGBA MAE0.255/255、encoder relative RMSE2.27%。実画像ではbit一致しないため既定無効のまま。research/vae-tiles-{cafe,rgba}1024.json。小型convテストの完全一致を全モデルの保証としない。
- `--stream-dit --stream-refiners` はjointだけでなく画像/文章refinerも逐次ロードするBF16経路。小型モデルbit一致テストを追加（28件成功）。同一条件の実DiT first-step比較はresearch/bench_dit_matrix.py。全生成の品質と速度は別途検証する。
- 全34 Transformerブロック逐次の実重み検証（M1 Max 32GB/32GPU cores、MLX 0.32.2）。12-step scheduleの最初のCFG Euler更新を、同一原画/seed/条件、FFN 2048分割、fresh processで常駐版と比較。RGBA猫2層512: MLX peak11.993→0.887GiB、21.94→21.96s。bbox6層512:12.307→1.200GiB、43.37→44.11s。rigging11層512:12.656→1.644GiB、77.27→78.13s。cafe3層1024:13.345→2.388GiB、149.58→155.79s。全4ケースで更新後latentのSHA256一致、有限値、8実行失敗なし。macOS lifetime footprintも12.267→1.234、12.530→1.485、12.950→1.916、13.683→2.739GiB（参照VAEも含む）。常駐量は約22MiB。単一stepの比較であり全12stepのstreamed品質/速度、近似cacheの別原画品質は未確認。ディスクキャッシュは強制消去しない。research/dit-matrix.json。
- `--vae-eval-resnets` は畳み込みを分割せずdecoderのresnet毎に評価する。カフェnative1024人物latentでdecode peak4.613→2.857GiB、1.251→1.367秒、RGBA/latent decode完全一致。透明猫1024のreference latentでも4.664→2.883GiB、1.241→1.441秒、完全一致。2ケースのMLX peak比較、OS lifetime footprintは各ベンチ全体の値でmode別ではない。128行tileは数値差が出たので別の実験option。速度重視では通常版、メモリ重視ではeval-resnets。research/vae-eval-{cafe,rgba}1024.json。
- 全工程の比較runner research/bench_full_generation.py（resident/stream_all/cache/stream_cache）。今後は別原画・seed・多層の標準12step完成RGBAを評価して近似cacheの採否を決める。8GB/16GB実機の性能、全体peak、冷キャッシュSSD負荷は未計測。

### 全ステップ検証と高速化の次段階
温室3層512/seed42の既存BF16完成レイヤーを対照に、同じ条件テンソル・12step設定で全ブロック逐次版と近似cache版を完走させ、latent/RGBA一致・半透明境界・個別レイヤー目視・OS footprintを比較する。cacheの変化量を全体平均だけでなく出力frame/CFG branch別に観測し、局所的な変化を平均で隠さない。近似cacheの採用は完成画質に基づく。新規GPU実験は直列化し、失敗/未完了を明記する。

### 全ステップのBF16省メモリ経路
温室512/3層/seed42、既存と同一conditionから全11有効Euler更新・VAE復号を完走。全34block逐次、CFG lockstep、FFN 2048分割、VAE resnet評価分割。最終3層latentと3枚RGBA/合成の全要素が既存BF16常駐版と完全一致。DiT peak12.237→0.951GiB、decode peak1.059GiB、プロセスlifetime physical footprint1.549GiB（条件再利用）。366.05秒、旧実行418.43秒だが別時点・条件生成有無・他GPU負荷の差があり速度比較は参考。画質の絶対評価ではなく元BF16品質の保存。遮蔽背景のぼけは残存。research/greenhouse-stream-all-{full,compare}.json。
- 近似キャッシュの判定に出力frame（frame0含む）、参照frame、caption/pad、CFG branch別の相対L1を記録。 `--block-cache-frame-guard` は各groupの最大値が閾値内の場合だけ再利用する。全体平均に埋没する変化を検出するがpixel-level品質保証ではない。逐次CFGの各branchが独立にtailをスキップでき、必要なblockだけを共通loadする。既定無効。小型テストで一方だけhit/両方hit/強制refreshを確認。
- `--head-chunk N` はdense Q/K/VをN headsごとに投影・SDPAし、出力を連結して同一out projectionを行う。key範囲を削らない。マスクとquery trimも維持する。GEMM kernelの選択差があり得るため既定無効、実サイズベンチで評価。

### 温室での全工程キャッシュと多層Attention実測
- 温室512/3層/seed42、同一condition、同一全逐次BF16経路でframe/CFG branch guard付き近似cacheを検証。step3/5/7/9で両CFGのtailを再利用し、全11有効ステップ完走。193.647秒、DiT peak1.537GiB、macOS lifetime physical footprint1.869GiB。比較対象のcacheなし366.052秒/0.951GiB/1.549GiB。実行時の他GPU負荷・OS file cache状態は異なるため、1.89倍は参考比。cache hit 1.63–1.65秒、同一runのfull step25.68–26.94秒。前景花/人物binary alpha IoU 99.19%/99.77%、soft alpha IoU 98.15%/99.60%、合成RGB MAE1.240/255、latent相対RMSE5.60%。目視では大きな追加破綻なし、背景色/花の縁/衣装微細差あり。完全一致ではない。既定無効。別seed、非イラスト、多層/1024の全生成は未検証。research/greenhouse-stream-guarded-{full,compare}.json。
- Attention head chunk実測（実checkpoint第1joint block attention重み、実測sequence長13376/21312、合成BF16 activation、2回交互測定）。全head/15/10/5で出力完全一致。13376 tokensの追加peakは0.670/0.383/0.351/0.327GiB、中央値0.758/0.762/0.770/0.773秒。21312 tokensは1.067/0.686/0.508/0.495GiB、1.688/1.732/1.694/1.758秒。10 headsは1024相当で追加peak52.4%減、時間ほぼ同等。常駐分除外のattention単体値であり、DiT全体/実生成のpeakではない。実denoiser activationでの全step確認は今後。既定無効。research/attention-head-chunk.json。

### 生成品質の改善
ゴールは顔・瞳・毛束の忠実度、半透明境界と独立レイヤーの品質、遮蔽補完の改善。メモリ削減だけを品質改善としない。公式Layer対応は512/1024であり2048は外挿。まず既存カフェの同一原画・prompt・seed・CFGで12対20ステップを比較し、VAEの原画roundtripと同一latentのBF16/FP32復号で劣化源を切り分ける。近似cacheは使わず、個別RGBA・顔crop・髪を外した頭部・背景の目視を受入条件とする。高解像度、30/50step、局所分解、公式PyTorch比較は段階的に検証。未検証の品質向上を断定しない。
- 1248×832の実カフェでVAEの劣化を切り分けた。原画をBF16 VAEでencode/decodeした顔crop RGB MAE2.982/255、Ming生成の同領域10.857/255。BF16 checkpointをFP32演算に昇格して同じ生成latentをdecodeしても10.861/255。目視も明確な改善なし。VAE精度を変更しない。原画入力は両方式とも正規化後BF16化。research/vae-quality-cafe1024.json。
- 既存native1024生RGBAへの原画保護候補: 全alphaを変更せず、各層alpha/透過率とも.995以上、境界から7px以上、原画と合成の局所低周波RGBが近い領域にだけ原画RGBを混合。1536×1024、顔crop MAE11.919→9.576/255、全体12.929→11.654。髪/衣装の線が回復。髪を外す/35px移動して目視し、大きな追加ghostは見当たらず。背景変更なし。α境界や瞳形状は未改善。native生成改善と区別し、現行作品を置換しない。research/source_fidelity.py, research/source-fidelity-cafe1024.json、候補原本 outputs/cafe-3-native1024-source-guarded。
- カフェ512/3層/20step/seed42/CFG2の完全BF16・全逐次生成を実行開始。12step基準と同一原画・条件。checkpoint-every 1、全有効stepで保存。完走してから比較し30/50stepの追加要否を判断する。実行ログ weights/logs/quality-20step.log、原本 outputs/cafe-3-bf16-512-20step-s42。2048 Layerは公式の対応外で、未実施。
- 512/3層/seed42/CFG2の12対20step比較完了。原画RGB MAE7.584→7.582、顔crop8.598→8.791、306.22→539.21秒（別時点）。個別RGBA目視で明確な品質向上なし。単一caseなのでステップ数一般の結論ではないが、30/50を優先しない。次は以前の6層顔crop(320,0,930,630)の同一SHA256入力・prompt・seedを用いた1024実生成。画質候補は現行公開版と分ける。
- 原画とのcommon optical-flow alignment（順逆整合性・局所誤差改善・変形Jacobianを制約、全RGBAをpremultipliedで同じ変形）を実native1024に検証。原画保護のみの顔MAE9.576→位置合わせ併用9.525、目視で明確な改善なし。隠れ部分とαも変形するため不採用。research/register_layers.py、research/cafe-registration-compare.json。再生成可能な候補画像は削除。
- 6層顔局所分解の旧512基準を目視再確認。髪/眉/眼/口/顔baseは生成できるが、背景に大きな頭部/髪の重複残像がある。目/口には周囲皮膚も含まれる。1024でこれらが解決するかを評価し、単なる解像感や合成MAEだけで採用しない。元画像のcrop(320,0,930,630)を再生成し旧runのSHA256一致確認済み。新run outputs/cafe-face-6-native1024-s42、同一prompt/seed/CFG/12step、全BF16・全block streaming・FFN2048分割・head chunk10・VAE eval分割、各step checkpoint。head chunkは単体bit一致検証済みだが全実生成一致は未証明。近似cacheなし。1024完走後は compare_refinement.py --face-box 0 0 1 1 で全6層の比較。30/50step、2048外挿、公式PyTorch全生成比較は未実施。

### 全身リグ用の実分解
living-illustration/assets/fullbody/neutral.png はユーザー参照からegoで制作したAポーズ・ポニーテールの実画像。9層の髪/左右腕/顔首/胴/左右脚/後ろ髪/白背景を分解する。初回512、12step、CFG2、seed42、全BF16・全block逐次・FFN2048分割・checkpoint。個々の関節で隠れた部分を見てから1024局所/全身を選ぶ。前回カフェの1024顔6層は完走したが原画MAEが11.52→25.67に悪化、解像度だけで品質を判断しない。
- 全身9層実生成完走。416×640、807.54秒（条件生成含む）、DiT peak1.592GiB、復号1.144GiB、近似キャッシュなし。実9層を全身WebGL2リグへ使用、元RGBAはoutputs内。research/fullbody-9-result.json。全身リグの制作・実動作評価はliving-illustrationのREADME/rig-validation.json。高解像度全身、自然な目/口、極端な関節ポーズの品質は未達。

## 外部実装の参考資料
[Studio Yebisu Layer分解の調査と援用方針](research/yebisu-layer-findings.md) — 階層分解、感度別量子化、PSD出力の検証候補。参照原本のrevisionとSHA256を固定。

### 速度優先の再検証
512級の多層生成で10分以上かかることが実用上の障害。作例追加より速度を優先する。32GB Macでは常駐BF16経路も比較対象にし、単なる最小メモリ化を目標にしない。最優先はDiTの実評価回数削減（frame guard付き残差cache、CFG再利用、少stepのscheduler）、次に同一評価の高速化（CFG batch、融合投影、最終block query省略、同期削減）。各候補は従来12step BF16の同一原画・prompt・seedと比較、個別RGBAのsoft/binary alpha IoU、暗/明背景上の差、合成MAE、独立部位の目視を確認。新規多層・写実・文字の品質を検証するまで既定変更しない。実用目標は512多層2〜3分以内（未達、目標値）。最初に雪国5層の保存済み条件を使用した常駐BF16＋guard付きcache候補を実生成する。別GPU処理との競合は記録し、単独実行時の厳密な速度比較と混同しない。
- 雪国5層512の常駐BF16＋CFG batch＋packed QKV＋frame guard .18/max_hits2: 248.84秒、peak13.976GiB、cache hit 3/4/6/7/9、full median37.13s/hit median2.27s。旧逐次657.07秒と別時点（旧は条件生成込み、候補は再利用、GPU競合も異なる）なので2.64倍は参考。原画とのRGB MAE13.79→24.02、旧RGBAとの合成MAE13.57、山のbinary/soft alpha IoU86.67/84.95%、空の色が極端に変化。目視でも森林に家屋の重複増加。**不採用、ギャラリーを置換しない。** キャッシュとbatch等の複合候補なので原因の単独特定は未実施。research/speed-snow-village-guarded2-{result,compare}.json。32件テスト成功。次は同一雪国実条件のfirst-stepで、省メモリbaselineと常駐融合＋最終query省略（cacheなし）を独立プロセスで比較し、低誤差の演算高速化を切り分ける。
- 性能検証ページ: https://ming-case-gallery.living-illustration.pages.dev/performance/ 。全生成4比較・DiT 4入力・条件生成28実行・量子化7方式を分離。生RGBAを比較し、不採用例も表示する。
- 少ステップ候補: `--solver ab2` は既存sigma scheduleのまま直前の速度から可変step幅の2次Adams–Bashforthを適用する。step幅比が2を超える場合はEulerへ戻す。追加DiT評価なしだが品質・速度の改善は未証明。従来Eulerが既定。cache/CFG再利用/warm start/checkpointとは併用禁止。CPU上の線形速度・一定速度・step比guard・小型モデル統合テストで検証。別GPU生成が稼働中のため実モデルの8step Euler対AB2および12step基準比較は未実施。
- 20→12 stepのカフェ実画像比較: 539.21→306.22秒（別時点・逐次/常駐の違いあり、参考）、基準との合成RGB MAE1.329、毛髪soft alpha IoU97.36%、人物99.56%。見た目は概ね同等、既存背景のぼけは残る。research/cafe-euler20-vs12-compare.json。
- 温室の8step AB2実生成: 285.49秒、DiT peak0.995GiB、7有効更新（AB2 5回、Euler 2回）。12step Euler 366.05秒・11有効更新に対して合成RGB MAE1.786、花soft alpha IoU97.00%、人物99.41%、原画MAE9.602→9.468。全3層を目視し、人物・花を概ね保持、隠れた植物に差。GPU競合あり、8step Eulerの対照未実施のため採用保留。research/speed-greenhouse-ab2-8-{result,compare}.json。性能ページに両比較を掲載。CPU/GPU全36テスト成功（CPU指定時にMetalへ進んでいたmodulated RMSNormを修正）。次に温室8step Eulerを同一条件で実行、AB2固有効果を比較。その後雪国5層・文字6層で検証。first-step runnerには常駐・逐次・融合・trim・eval間隔・CFG batch・packed QKVの独立モードとlatent誤差、既知GPU競合の観測を追加（新規実計測は未実施）。
- 温室8 Euler対照完了: 同一条件テンソルを数値完全一致で確認。184.25秒（7実更新、DiT peak0.951GiB）、12 Eulerとの合成MAE1.776、花soft alpha IoU97.29%、人物99.42%、原画MAE9.462。8 AB2は原画MAE9.468、12 Eulerとの合成MAE1.786。全3層を目視し、両者とも概ね形状保持、隠れ背景に差。AB2の明確な優位なし。現時点では温室の8 Eulerを低step候補とするが、既定は変更しない。GPU負荷差があるため184秒対285秒は積分法の速度差ではない。次は6 Eulerを同条件で検証し、その後雪国5層・文字6層で検証。research/speed-greenhouse-euler-8-{result,compare}.json と research/speed-greenhouse-euler-ab2-8-compare.json。
- 温室6step比較: 公式shift6 121.65秒、shift3 120.54秒、いずれも5有効更新/DiT peak0.951GiB。条件生成済みから、同一BF16逐次経路・同一seed・条件テンソル完全一致。12 Eulerとの合成MAEは2.190→1.580、花soft alpha IoU97.42→97.65%、人物99.32→99.46%。原画MAE9.416→9.499（微増）、背景層の基準RGB差3.289→3.330（改善なし）。目視で人物・花は概ね維持、隠れた背景はぼける。512/3層の前景編集では約2分の候補に到達。全面採用せず、次に雪国5層とポスター6層で8/6 stepを検証。実験用 `--scheduler-shift 3` を追加し既定は公式6のまま。別時点の12/8stepとは速度比参考。research/speed-greenhouse-euler-6{,-shift3}-{result,compare}.json、research/speed-greenhouse-shift6-vs3-compare.json。41 CPUテスト成功。

- 雪国5層の6 Euler / shift3実生成: 178.997秒（条件再利用）、DiT peak1.159GiB、5有効更新。12step基準657.07秒は条件生成込みの別時点計測。条件テンソルは完全一致。基準との合成RGB MAE3.931、原画MAE13.794→13.673だが森林soft alpha IoU52.74%、山83.16%。家屋・橋・雪道が森林層に重複、村層にも前景の岩・草が残る。山境界もぼける。全レイヤー目視で不採用。性能ページで生RGBAを比較可能。次は雪国8 Euler対照、ポスター6層、ガラス商品。research/speed-snow-village-euler-6-shift3-{result,compare}.json。

- 雪国5層8 Euler（公式shift6）: 259.19秒（条件再利用）、7有効更新、DiT peak1.159GiB。条件テンソル完全一致。基準との合成MAE3.010、森林soft alpha IoU86.55%（可視98.01%、遮蔽82.51%）、山92.56%。全5層を目視し森林に大きな家屋・前景岩の残留を確認、12step版の置換は不採用。6step shift3より改善するがshiftも異なる。性能ページにレイヤー除去と基準透過率で重み付けした可視/遮蔽部の数値を掲載。97テスト成功、2スキップ。research/speed-snow-village-euler-8-{result,compare}.json。
