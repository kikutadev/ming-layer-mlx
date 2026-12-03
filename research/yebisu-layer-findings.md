# Studio Yebisu の Layer 分解から援用する技術
調査日: 2026-12-03。対象は Ming Layer MLX と living-illustration の全身・表情リグ。完成条件はパーツ数ではなく、元絵の魅力・同一性・遮蔽補完・自然な全身/顔の連続操作を保つこと。

## 出典・参照資料
- [投稿](https://x.com/studio_yebisu/status/2128434472823763239)
- [公開リポジトリ（固定 revision）](https://huggingface.co/StudioYebisu-ship-it/Ming-Image-0.2-Design-Layer-FineQuant-ComfyUI/tree/9004a6786ea01f407331dbaff90f3d71dd0fd93e)
- [公式ベースモデル](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer)
- ローカルの原本は `research/yebisu-reference/`。README、MIT LICENSE、4 workflow、8 benchmark JSON、PSD converter、decomposition report の16点。Git管理外。重みや画像・PSD・動画本体は取得しない。取得元 revision・各ファイル SHA256 は [manifest](yebisu-reference-manifest.json) に固定した。

## 確認済みの事実
- 別の学習済み分解モデルではなく、既存 MLX 移植と同じ Ming-Image-0.2-Design-Layer。Layer 固有の connector、MLP、tokenizer が必要。ComfyUI のノードや CUDA 専用の量子化形式を導入する必要はない。
- VTuber 作例は 672×896、11 layers、12 steps、CFG2、seed42、Euler/simple、INT8/BF16 mix。L4上の DiT 316.85秒、peak VRAM 9.966 GiB（TE peak 18.807 GiB は別）。モデル重量 TE+DiT 21.25 GiB。BF16 45.02 GiB、W4A8 13.57 GiB。Macでの測定値ではない。
- 作例の生成 composite 対原画 PSNR 36.372 dB、SSIM .9877、独立層を積み直した画像対原画 PSNR 29.817 dB、SSIM .9532。前者をリグ素材の忠実度と混同しない。量子化ベンチの SSIM .9990 は BF16 出力に対する別の比較。
- 11層は前髪、両目、眉、口、顔首の下地、トップス、両腕手、ボトムス、両脚靴、後ろ髪、背景。左右の腕・脚は一括なのでそのまま全身独立操作用には不足。
- PSD converter は alpha <4 の画素を除き、tight bbox と元のキャンバス座標、レイヤー順を保持。これは低alphaを変更する処理であり完全無損失ではない。既存 MLX の低alpha遠方ノイズ除去と比較する。
- 階層再分解は投稿者の今後の構想であり、公開11層作例で実証済みではない。動画・画像・PSD本体の目視/読み込みは未実施。

## 優先する検証・採否基準
1. **顔と手の階層分解**: 既存全身9層と局所6層の結果を利用し、元絵から余白付きで顔や手を切り出し、左右眼、瞳、白目、まつ毛、眉、口、顔下地など必要な部位を別々に生成する。顔のような狭いパーツは全身11層に含めるだけでは画素数が不足する。crop座標とscaleを保存し、親レイヤーと置換・合成できることを確認。512/1024両方の候補を比較（既存カフェ1024顔分解は512より劣化したため解像度だけで採用しない）。親の可視部分を保ち、遮蔽復元を上書きしない。目・口の二重化、肌や髪の残留、独立移動時の穴・継ぎ目を確認する。表情や視点の差分原画、関節別補正形状は引き続き必要。分解層数増加はゴールではない。
2. **同一条件の比較**: 公開 workflow の具体的な部位・色・除外指定を既存紫髪キャラクター用に翻案する。必要なら公開入力を別途取得し、同一入力・12 steps/CFG2・seed・解像度・層順を揃えて BF16 MLX と比較する。Euler の実装、CFG 定義（現行MLXは公式 pos + cfg*(pos-neg)）、sigma schedule、前処理、初期frameとnoiseの差を先に確認。設定名の一致だけで等価としない。生成 composite と再合成は別測定し、各RGBAのalpha、遮蔽時の内容、顔局所の忠実度、動かした際の品質を評価する。NVIDIAとMacの公開値だけで速度優劣を断定しない。
3. **感度別混合精度**: `benchmarks/dit_sensitivity.json`、`dit_plans.json`、TE側の同名ファイルと build/verify report を候補選定に使う。公開 NVFP4計画で高精度保護される joint block は19,23,24,25,26,27,28,29とrefiner。W4A8の計画は別（同じ保護設定とみなさない）。MLXの既存BF16逐次ロード、Q8およびQ4/Q6等で独自感度を測り、ブロック/演算別保護を検証する。現行のBF16逐次ロードは温室3層で常駐版と完全一致しDiT peak 0.951 GiB。重量削減だけでは採用せず、同一条件の時間、MLX peak、OS footprint、個別レイヤーと顔品質で選ぶ。CUDA形式をそのまま読み込むことは目標外。
4. **PSDとトリミング**: `scripts/layers_to_psd.py` を参考に、既存 ORA と共通のRGBA原本からPSD出力する候補を検討。alpha閾値0/4と現行ノイズ除去を比較し、細い髪・半透明境界を保つ。bbox、元座標、名称、順序、PSD再読込時の合成結果を検証。PSD対応そのものは自然な動きのボトルネックではなく優先度は低い。

既存の `living-illustration` の演技・表情制作と競合させない。今回は調査と参考原本保存のみで、追加推論・量子化・PSD移植・リグ変更は未実施。

## 参照原本の復元
モデルをcloneせず、リポジトリルートから次の処理で必要な原本のみ再取得し SHA256 照合できる（curl使用）。
```python
import hashlib, json, subprocess
from pathlib import Path

m = json.loads(Path("research/yebisu-reference-manifest.json").read_text())
for f in m["files"]:
    url = f"https://huggingface.co/{m['repo']}/raw/{m['revision']}/{f['path']}"
    data = subprocess.check_output(["curl", "-fsSL", "--max-time", "30", "--max-filesize", "5000000", url])
    assert hashlib.sha256(data).hexdigest() == f["sha256"], f["path"]
    p = Path("research/yebisu-reference") / f["path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
```
