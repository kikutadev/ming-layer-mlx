# Ming Layer MLX
目的: Ming-Image-0.2-Design-LayerをApple M1 Max 32GBでネイティブMLX推論し、キャラクターの遮蔽順RGBAパーツと矩形指定の抽出結果をゲーム・漫画制作で利用する。
完了条件: 公式512/1024 bucket、12 steps、CFG 2.0、公式サンプルから実PNGレイヤーを出力。合成と個別パーツを目視評価し、速度・メモリ・量子化誤差を測定。CUDA/ComfyUI不要。
計画: 公式コードと既存T2I MLX移植を比較→画像条件・多層DiT・VAEの差分を実装→分割ダウンロード/変換→少数レイヤーから実推論→rigging・bboxの比較。
現状: 未推論。公式重み60.71 GiB、空き約68 GiBのため全量一括DL禁止。重みはGit外。まず部品単位で検証する。
