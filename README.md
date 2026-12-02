# Ming Layer MLX
目的: Ming-Image-0.2-Design-LayerをApple M1 Max 32GBでネイティブMLX推論し、キャラクターの遮蔽順RGBAパーツと矩形指定の抽出結果をゲーム・漫画制作で利用する。
完了条件: 公式512/1024 bucket、12 steps、CFG 2.0、公式サンプルから実PNGレイヤーを出力。合成と個別パーツを目視評価し、速度・メモリ・量子化誤差を測定。CUDA/ComfyUI不要。
計画: 公式コードと既存T2I MLX移植を比較→画像条件・多層DiT・VAEの差分を実装→分割ダウンロード/変換→少数レイヤーから実推論→rigging・bboxの比較。
現状: レイヤー分解の全体推論は未実施。公式重み60.71 GiB、空き約68 GiBのため全量一括DL禁止。重みはGit外。まず部品単位で検証する。

## 初期移植の実績
- 公式コード `inclusionAI/Ming-Image` revision `041945f5c36d20cbf0fc6debc0a810a747e19644` を research/upstream にクローン。
- 公式 Layer checkpoint revision `8cee63bf56703672f8a3a3b0a92fb34b9424d1ec` の設定と実VAEを取得。
- 既存T2I MLX実装 `amarck/Ming-Image-0.2-Design-MLX` revision `167212531758b9eabe443fdddc548c11d2281e22` を参照・MITコードを利用。
- 多層DiT: F/H/W順のpatchify・RoPE、学習済みpadding、参照latentの末尾連結、生成フレームの切り出し。CFGは公式の pos + cfg*(pos-neg)、メモリ節約の逐次CFG。初期フレームを除外。
- 公式RGBA VAE: single-frame encoder/decoderの重みを厳密ロード、実画像を512x512にリサイズして往復。結果は research/vae-smoke.json（分解品質の検証ではない）。
- 小型乱数モデルのテスト3件成功。実DiT・MLLM重み未ロード。まだ画像からRGBAレイヤーを生成するCLIはない。

## 残り
1. BailingMM2のvision tower・画像トークン挿入・位置ID・connectorを移植し、公式の画像入力と照合。T2I移植のtext-only encoderだけでは不十分。
2. safetensors indexに従うコンポーネント別・シャード別変換を実装。原本と変換済み全量を同時保管しない。MLLMとDiTの量子化を別々に評価し、BF16の品質を基準にする。
3. 実DiTで512 bucket・2〜3層、逐次CFG、各段階のメモリ解放を検証。次いで公式rigging 11層とbbox 6層。1024は実測を見て拡張。
4. オクルージョン順のRGBA合成とパーツ単独の見た目・隠れ領域・アルファ境界を確認。速度、ピークメモリ、元画像の再構成と個別パーツの品質を記録。

検証コマンド: 既存MLX Python環境から `python -m pytest -q tests`。必要パッケージは mlx, numpy, pillow, pytest。

## 成果物の受入条件（2026-12-03）
Ming-Image-0.2-Design-Layerの実推論を主役にする。既存 living-illustration のego原画を入力に、生成されたRGBAレイヤーの遮蔽順・隠れ領域・合成・可動範囲を確認し、価値のあるパーツ編集またはリアルタイムアニメーションを公開プレビューに統合する。SAM3/LaMaのみの作品を完成と数えない。
通常DesignとLayerの公式MLLMの7シャードのSHA-256が一致。既存の通常Design MLXのQ8 MLLMを再利用可能（Layer固有のtokenizer、connector、MLP、DiTを別途使用）。Visionは公式重みから取得しネイティブ移植する。変換時は必要なバイト範囲のみ取得・分割処理し、メモリを段階解放。Q8の品質は別途比較が必要。
