# キーボード打鍵時の手指動画像を用いた継続認証方法の検討-プログラム

## フォルダ構成

```
research/
├── data/
│   ├── collected/
│   ├── training/
│   ├── validation/
│   │   ├── enrollment/
│   │   └── probe/
│   └── test/
│       └── probe/
├── experiments/
│   ├── exp001/
│   │   ├── config.json
│   │   ├── assign.csv
│   │   ├── clips.csv
│   │   ├── data/
│   │   ├── landmarks/
│   │   │   ├── training/
│   │   │   ├── validation/
│   │   │   │   ├── enrollment/
│   │   │   │   └── probe/
│   │   │   └── test/
│   │   │       └── probe/
│   │   ├── samples/
│   │   │   ├── training/
│   │   │   ├── validation/
│   │   │   │   ├── enrollment/
│   │   │   │   └── probe/
│   │   │   └── test/
│   │   │       └── probe/
│   │   ├── sample_indices/
│   │   │   ├── training/
│   │   │   ├── validation/
│   │   │   │   ├── enrollment/
│   │   │   │   └── probe/
│   │   │   └── test/
│   │   │       └── probe/
│   │   ├── models/
│   │   │   ├── bow.npy
│   │   │   ├── bop.npy
│   │   │   └── bomp/
│   │   │       ├── left.npy
│   │   │       └── right.npy
│   │   ├── histograms/
|   │   |   ├── validation/
|   │   |   │   ├── enrollment/
|   │   |   │   └── probe/
|   │   |   └── test/
|   │   |       └── probe/
│   │   ├── threshold/
│   │   ├── offset/
│   │   └── results/
│   │
│   ├── exp002/
│   │   ├── config.json
│   │   ├── assign.csv
│   │   ├── data/
│   │   ├── samples/
│   │   ├── sample_indices/
│   │   ├── models/
│   │   ├── histograms/
│   │   ├── threshold/
│   │   ├── offset/
│   │   └── results/
│   │
│   └── exp003/
│       ├── config.json
│       ├── assign.csv
│       ├── data/
│       ├── samples/
│       ├── sample_indices/
│       ├── models/
│       ├── histograms/
│       ├── threshold/
│       ├── offset/
│       └── results/
│
└── src/
    ├── experiment_utils.py
    ├── video_recorder.py
    ├── prompt_input.py
    ├── prompt_capture.py
    ├── freetext_capture.py
    ├── assign_data.py
    ├── extract_sample.py
    ├── build_codebook.py
    ├── encode_histogram.py
    ├── calculate_offset.py
    ├── calibrate_threshold.py
    ├── authenticate.py
    └── evaluate.py
```

## データの保存と処理の流れ

実験は、実験番号ごとに設定と生成物を分離して管理します。
被験者番号は`XX`、プロンプト番号は`YY`、実験番号は`EE`として、
ファイル名やディレクトリ名に以下の形式を使用します。

- 被験者番号: `sXX`
- プロンプト番号: `pYY`
- 自由入力録画番号: `fYY`
- 実験番号: `expEE`

主な処理と生成物は、次の順序で利用します。

| 順序 | 処理 | 入力 | 出力 |
| --- | --- | --- | --- |
| 1 | `prompt_capture.py`、`freetext_capture.py`または`video_recorder.py`で録画 | 被験者番号、プロンプト番号または録画番号、保存先 | `data/<分割>/<サブセット>/sXX_pYY.mp4`または`sXX_fYY.mp4` |
| 2 | `assign.csv`で実験に使う動画と分割先を指定 | `data/collected/`の動画 | `experiments/expEE/assign.csv` |
| 3 | `extract_landmarks.py`でフレームごとのランドマークを抽出 | `assign.csv`と`data/collected/`の動画 | `experiments/expEE/landmarks/` |
| 4 | `extract_sample.py`で時間窓サンプルを作成 | ランドマークと設定の`L` | `experiments/expEE/samples/`と`experiments/expEE/sample_indices/` |
| 5 | `build_codebook.py`でコードブック学習 | training入力サンプルと実験設定の`L`、`D`、`seed` | `experiments/expEE/models/codebook.npy` |
| 6 | `encode_histogram.py`でヒストグラム作成 | 入力サンプルとコードブック | `experiments/expEE/histograms/<分割>/<サブセット>/sXX_pYY.npy` |
| 7 | `calibrate_threshold.py`で閾値決定 | 被験者ごとのvalidationヒストグラム | `experiments/expEE/threshold/sXX_threshold.npy`、`experiments/expEE/threshold/sXX_threshold.json` |
| 8 | `authenticate.py`で本人認証 | test/probeヒストグラムと被験者閾値 | `experiments/expEE/results/authentication.csv` |
| 9 | `calculate_offset.py`でオフセット空間を計算 | validation/enrollment・probeの入力サンプルとコードブック | `experiments/expEE/offset/validation/` |

クリップ単位で処理する場合は、`assign.csv`の代わりに`clips.csv`を用いて、
ランドマークと時間窓サンプルを一度に抽出できます。

### 実験設定

各実験の設定は、次のファイルに保存します。

```text
experiments/expEE/config.json
```

設定には、連結するフレーム数`L`、コードワード数`D`、乱数シード`seed`、
使用する手法`method`、および動画データのディレクトリ`data`を記述します。
`data`が相対パスの場合は設定ファイルがある実験ディレクトリから解決します。
ランドマーク抽出は`assign.csv`と`data/collected/`を、サンプル抽出は実験内の
`landmarks/`を入力に使い、これらの抽出処理では設定の`data`を参照しません。
設定の`data`項目は現行の設定形式に従って記述します。

### 保存先とファイル名

録画動画は、収集目的に応じて次のいずれかへ保存します。

| 保存先 | 用途 |
| --- | --- |
| `data/collected/` | 一時的な収集データ用（既定） |
| `data/training/` | コードブック学習用 |
| `data/validation/enrollment/` | 被験者登録用 |
| `data/validation/probe/` | 閾値較正用 |
| `data/test/probe/` | 認証性能評価用 |

各生成ファイルの対応関係は、次のとおりです。

| 種類 | 保存形式 |
| --- | --- |
| 収集動画 | `data/collected/<assign.csvのvideo欄>` |
| フレームごとのランドマーク | `experiments/expEE/landmarks/<dir>/<video相対パスを.npyに変更したパス>` |
| 入力サンプル | `experiments/expEE/samples/<dir>/<video相対パスを.npyに変更したパス>` |
| サンプルのフレーム番号 | `experiments/expEE/sample_indices/<dir>/<video相対パスを.npyに変更したパス>` |
| コードブック | `experiments/expEE/models/codebook.npy` |
| ヒストグラム | `experiments/expEE/histograms/<分割>/<サブセット>/sXX_pYY.npy` |
| オフセット空間 | `experiments/expEE/offset/validation/sXX_pYY__sAA_pBB.csv` |
| 閾値 | `experiments/expEE/threshold/sXX_threshold.npy` |
| 閾値メタデータ | `experiments/expEE/threshold/sXX_threshold.json` |

例えば、被験者3、プロンプト7の動画を`validation/enrollment`に割り当てる場合、
主なファイルは次のとおりです。

```text
data/collected/s03_p07.mp4
experiments/exp01/landmarks/validation/enrollment/s03_p07.npy
experiments/exp01/samples/validation/enrollment/s03_p07.npy
experiments/exp01/sample_indices/validation/enrollment/s03_p07.npy
experiments/exp01/histograms/validation/enrollment/s03_p07.npy
```

## 実行方法

以下では、プロジェクトルートをカレントディレクトリとして実行します。

### プログラム一覧

| プログラム | 概要 | 主な用途 |
| --- | --- | --- |
| `webcam_preview.py` | Webカメラのライブ映像をウィンドウ表示します。録画は行いません。 | カメラ映像の確認 |
| `video_recorder.py` | Webカメラ映像を単独で録画します。 | カメラ動作の確認や、プロンプト入力を伴わない録画 |
| `prompt_input.py` | `prompts.json`からプロンプトを選択し、キーボード入力を表示・判定します。 | プロンプトと入力画面の単独確認 |
| `prompt_capture.py` | プロンプト入力とWebカメラ録画を同時に実行します。 | 被験者データの収集 |
| `freetext_capture.py` | 自由入力とWebカメラ録画を同時に実行します。 | 自由な文章を入力するデータの収集 |
| `assign_data.py` | 割り当てCSVに基づいて収集済み動画を実験用フォルダへコピーします。 | 実験データの準備 |
| `extract_landmarks.py` | 割り当てられた収集済み動画からフレームごとのMediaPipeランドマーク特徴量を保存します。 | 動画からランドマークへの変換 |
| `extract_sample.py` | ランドマーク配列から時間窓サンプルと開始フレーム番号を保存します。 | ランドマークから入力サンプルへの変換 |
| `extract_clips.py` | `clips.csv`の区間ごとにランドマーク、時間窓サンプル、開始フレーム番号を保存します。 | クリップ単位の抽出 |
| `build_codebook.py` | 実験設定とtrainingサンプルからBoWコードブックを作成します。 | コードブックの学習 |
| `encode_histogram.py` | 入力サンプルをコードブックへ割り当て、L1正規化したヒストグラムを作成します。 | validation/testヒストグラムの作成 |
| `calculate_offset.py` | validation/enrollmentとvalidation/probeの全ペアについて、同一コードワードのフレーム差をCSVへ保存します。 | BoP用オフセット空間の確認 |
| `calibrate_threshold.py` | validationの本人・他人ヒストグラムから被験者ごとの閾値とメタデータを決定します。 | 被験者ごとの閾値較正 |
| `authenticate.py` | test/probeヒストグラムを登録被験者と照合し、本人・他人判定をCSVへ保存します。 | 1対1照合と認証 |

各スクリプトの引数は、次のようにヘルプ表示できます。

```powershell
python src\<プログラム名>.py --help
```

### `webcam_preview.py`

Webカメラのライブ映像をウィンドウに表示します。プロンプト入力や録画は行いません。
表示ウィンドウ上で`q`キーまたは`Esc`キーを押すと終了します。

```powershell
python src\webcam_preview.py
python src\webcam_preview.py --camera-index 1
```

### `video_recorder.py`

Webカメラ映像を単独で録画します。保存先は`data/`です。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `filename` | 位置引数 | 保存するファイル名（例: `session01.mp4`） | なし |
| `--camera-index` | int | 使用するカメラ番号 | `0` |

ファイル名に拡張子を指定しない場合は`.mp4`を付加します。
録画中は`q`キーまたは`Esc`キーで終了できます。

```powershell
python src\video_recorder.py session01.mp4
python src\video_recorder.py session01.mp4 --camera-index 1
```

### `prompt_input.py`

`prompts.json`から指定したプロンプトを表示し、キーボード入力を判定します。
録画は行いません。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `prompt_index` | 位置引数 | 使用するプロンプト番号（1以上） | `1` |

入力中の動作は次のとおりです。

- 改行位置でEnterを押すと改行を挿入します。
- 改行位置以外でEnterを押すと無視します。
- プロンプト末尾でEnterを押すと入力を確定します。
- Escキーを押すと、入力が一致しなくても終了します。

```powershell
python src\prompt_input.py 7
```

### `prompt_capture.py`

プロンプト入力とWebカメラ映像を同時に収集します。保存名は
`sXX_pYY.mp4`で、被験者番号とプロンプト番号をゼロ埋めした形式です。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `subject_index` | 位置引数 | 被験者番号 | なし |
| `prompt_index` | 位置引数 | プロンプト番号 | なし |
| `--camera-index` | int | 使用するカメラ番号 | `0` |
| `--save-dir` | choice | 保存先（`collected`、`training`、`validation/enrollment`、`validation/probe`、`test/probe`） | `collected` |
| `--force` | flag | 同名の既存動画を上書きする | 指定なし |

保存対象の動画が既に存在する場合は警告を表示して録画を開始しません。
既存動画を明示的に上書きする場合のみ`--force`を指定します。

```powershell
# 被験者3のプロンプト7をcollectedへ保存（既定）
python src\prompt_capture.py 3 7

# validation/enrollmentへ保存
python src\prompt_capture.py 3 7 --save-dir validation/enrollment

# カメラ番号1を使用
python src\prompt_capture.py 3 7 --camera-index 1

# 同名の既存動画を上書き
python src\prompt_capture.py 3 7 --save-dir validation/enrollment --force
```

### `freetext_capture.py`

自由な文章を入力しながらWebカメラ映像を収集します。入力の一致判定は行わず、
入力文章自体は保存しません。動画名は自由入力用の`sXX_fYY.mp4`形式で保存されます。
Enterで改行し、矢印キーでカーソルを移動できます。Escで入力を終了すると録画を停止して保存します。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `subject_index` | 位置引数 | 被験者番号 | なし |
| `recording_index` | 位置引数 | 自由入力録画番号 | なし |
| `--camera-index` | int | 使用するカメラ番号 | `0` |
| `--save-dir` | choice | 保存先（`collected`、`training`、`validation/enrollment`、`validation/probe`、`test/probe`） | `collected` |
| `--force` | flag | 同名の既存動画を上書きする | 指定なし |

```powershell
# 被験者3の自由入力録画1をcollectedへ保存
python src\freetext_capture.py 3 1

# validation/probeへ保存し、既存動画を上書き
python src\freetext_capture.py 3 1 --save-dir validation/probe --force
```

### `assign_data.py`

`experiments/expEE/assign.csv`の`video`、`dir`列に基づき、
`data/collected/<video>`を`experiments/expEE/data/<dir>/<video>`へコピーします。
`video`は`data/collected/`からの相対パスで、`dir`は`training`や
`validation\enrollment`のような相対ディレクトリです。自由入力動画や
`clips/clip_001.mp4`のようなサブディレクトリ内の動画も指定できます。
コピー先に同名ファイルがある場合はスキップします。
明示的に上書きする場合は`--force`を指定してください。
このコピーは任意です。ランドマーク抽出は`experiments/expEE/data/`を使わず、
`data/collected/`から直接読み込みます。

```csv
video,dir
s01_p02.mp4,training
s03_f01.mp4,validation\probe
clips/clip_001.mp4,test\probe
```

```powershell
# exp02のassign.csvに従って動画をコピー
python src\assign_data.py 2

# コピー先の同名動画を上書き
python src\assign_data.py 2 --force
```

### `extract_landmarks.py`

`experiments/expXX/assign.csv`を読み、`data/collected/`内の割り当て動画から
フレームごとのランドマーク特徴量を抽出します。実験用`data/`への動画コピーは不要です。
各フレームは左右手のx/y座標84次元で、未検出の値はNaNとして保存します。
出力先は`experiments/expXX/landmarks/<dir>/<videoの相対パス>.npy`です。
既存ファイルは既定でスキップし、再抽出には`--force`を指定します。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `experiment` | 位置引数 | 実験番号（例: `1`は`exp01`） | なし |
| `--force` | flag | 既存のランドマークを上書きして再抽出する | 指定なし |

```powershell
# assign.csvに割り当てた動画からランドマークを抽出
python src\extract_landmarks.py 1

# 既存のランドマークを再抽出して上書き
python src\extract_landmarks.py 1 --force
```

### `extract_sample.py`

実験設定`experiments/expXX/config.json`の`L`を読み込み、
`experiments/expXX/landmarks/`内の割り当て済みランドマークからLフレームの時間窓サンプルを
作成します。時間窓には50%オーバーラップを使用し、サンプルを
`experiments/expXX/samples/`へ、各時間窓の開始フレーム番号を
`experiments/expXX/sample_indices/`へ保存します。フレーム番号は入力動画またはクリップ内の
フレーム番号です。既存のサンプルとフレーム番号が両方存在する場合は既定でスキップします。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `experiment` | 位置引数 | 実験番号（例: `1`は`exp01`） | なし |
| `--force` | flag | 既存の入力サンプルを上書きする | 指定なし |

```powershell
# assign.csvに割り当てたランドマークから入力サンプルを作成
python src\extract_sample.py 1

# 既存サンプルを再処理して上書き
python src\extract_sample.py 1 --force
```

### `extract_clips.py`

`experiments/expEE/clips.csv`を読み、`data/collected/`にある元動画の指定区間から
ランドマークと時間窓サンプルを抽出します。既定では`[start_sec, end_sec)`の半開区間
(開始時刻を含み、終了時刻を含まない)として扱い、FPSに基づいてフレーム範囲へ変換します。
終了時刻が元動画の長さを超える行や、重複した`clip_id`などがあれば抽出開始前にエラーにします。

CSVの列は`video,start_sec,end_sec,output_dir,clip_id`です。`video`は
`data/collected/`からの相対パス、`output_dir`は`test/probe`などの実験内相対パス、
時刻は秒で指定します。出力ファイル名は`<元動画名>_<clip_id>.npy`で、landmarks、
samples、sample_indicesの各ディレクトリに同じ相対パスで保存します。

```csv
video,start_sec,end_sec,output_dir,clip_id
s01_p05.mp4,0,10,test\probe,c001
s01_p05.mp4,10,20,test\probe,c002
```

```powershell
# exp03/clips.csvに従ってランドマークとサンプルを抽出
python src\extract_clips.py 3

# 指定したCSVを使用
python src\extract_clips.py 3 --clips-csv experiments\exp03\clips.csv

# 既存の生成物を上書き
python src\extract_clips.py 3 --force
```

### `build_codebook.py`

実験設定の`L`、`D`、`seed`と`training`サンプルを読み込み、BoWコードブックを
作成します。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `experiment` | 位置引数 | 実験番号（例: `1`は`exp01`） | なし |
| `--force` | flag | 既存のコードブックを上書きする | 指定なし |

既存のコードブックがある場合は既定で処理を停止し、上書きには
`--force`を指定します。

```powershell
python src\build_codebook.py 1
python src\build_codebook.py 1 --force
```

実行後は`experiments/exp01/models/codebook.npy`へ保存されます。

### `encode_histogram.py`

作成済みのコードブックを読み込み、validation/testの入力サンプルを
L2正規化したD次元ヒストグラムへ変換します。既存のヒストグラムは既定で
スキップします。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `experiment` | 位置引数 | 実験番号（例: `1`は`exp01`） | なし |
| `--split` | choice | 処理対象（`all`、`validation`、`test`） | `all` |
| `--subset` | choice | 処理対象（`all`、`enrollment`、`probe`） | `all` |
| `--force` | flag | 既存のヒストグラムを上書きする | 指定なし |

```powershell
# validation/testをすべて処理
python src\encode_histogram.py 1

# validation/enrollmentだけ処理
python src\encode_histogram.py 1 --split validation --subset enrollment

# test/probeだけ処理
python src\encode_histogram.py 1 --split test --subset probe

# 既存のヒストグラムを上書き
python src\encode_histogram.py 1 --force
```

### `calculate_offset.py`

validation/enrollmentとvalidation/probeの入力サンプルをそれぞれコードワードへ割り当て、
同一コードワードとなる全ての時間窓の組について、開始フレーム番号の差と出現回数を計算します。
各動画ペアのCSVは`experiments/expEE/offset/validation/`へ保存され、列は`offset,count`です。
既存サンプルにフレーム番号ファイルがない場合は、`extract_sample.py`を再実行して作成してください。

```powershell
# validationのenrollment × probe全ペアを処理
python src\calculate_offset.py 1

# 既存のオフセットCSVを上書き
python src\calculate_offset.py 1 --force
```

### `calibrate_threshold.py`

validationの本人・他人ヒストグラムを比較し、被験者ごとの閾値を決定します。
対象被験者を省略した場合は、`validation/enrollment`に登録されている全被験者を処理します。

閾値は本人類似度の最小値と他人類似度の最大値を比較して決定します。
分離可能な場合は2値の平均、分離できない場合は本人類似度の最小値を閾値とします。

閾値とメタデータは次のパスへ保存されます。

```text
experiments/expEE/threshold/sXX_threshold.npy
experiments/expEE/threshold/sXX_threshold.json
```

JSONには閾値、決定規則、本人・他人類似度の最小値または最大値、
各類似度の組み合わせ、および類似度の一覧を保存します。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `experiment` | 位置引数 | 実験番号（例: `1`は`exp01`） | なし |
| `subject` | 位置引数 | 対象被験者番号（省略時は全被験者） | 指定なし |
| `--force` | flag | 既存の閾値とメタデータを上書きする | 指定なし |

```powershell
# exp01の全被験者を処理
python src\calibrate_threshold.py 1

# exp01の被験者3だけ処理
python src\calibrate_threshold.py 1 3

# 既存の出力を上書き
python src\calibrate_threshold.py 1 --force
```

### `authenticate.py`

test/probeのヒストグラムと、validation/enrollmentに登録されたヒストグラムを比較し、
被験者ごとの閾値によって本人または他人を判定します。

登録ヒストグラムごとの判定を多数決し、同数の場合は判定保留とします。
認証対象ファイル名の被験者番号は正解ラベルとしてCSVに保存しますが、照合判定には使用しません。

| 引数 | 型 | 概要 | 既定値 |
| --- | --- | --- | --- |
| `experiment` | 位置引数 | 実験番号（例: `1`は`exp01`） | なし |
| `--probe-subject` | int | 認証対象の被験者番号（省略時は全被験者） | 指定なし |
| `--candidate-subject` | int | 照合対象の被験者番号（省略時は全被験者） | 指定なし |
| `--output` | Path | 認証結果CSVの出力先 | `experiments/expEE/results/authentication.csv` |

```powershell
# test/probeの全被験者を全登録被験者と照合
python src\authenticate.py 1

# 被験者3の認証対象を全登録被験者と照合
python src\authenticate.py 1 --probe-subject 3

# 被験者3の認証対象を被験者1だけと照合
python src\authenticate.py 1 --probe-subject 3 --candidate-subject 1

# 全認証対象を被験者1だけと照合
python src\authenticate.py 1 --candidate-subject 1
```

既定の出力先は次のとおりです。

```text
experiments/expEE/results/authentication.csv
```

CSVには認証対象ファイル名、正解ラベル、照合対象被験者、登録ヒストグラム、
類似度、閾値、各比較の判定、本人・他人判定数、多数決による最終判定を記録します。

### `evaluate.py`

`authentication.csv`を読み込み、照合先被験者ごとのTPR/FPRと、類似度スコアから
ROC AUCおよびEERを計算します。`subject`行は被験者別、`macro`行は被験者別指標の
平均、`micro`行は全比較をまとめた指標です。AUC/EERはgenuineとimpostorの両方を
含む被験者で計算し、片方しかない場合は空欄になります。既定の出力先は
`experiments/expEE/results/metrics.csv`と`experiments/expEE/results/roc_curve.png`です。
ROC図には被験者別曲線とmacro/micro平均曲線を描画します。曲線の算出には
`metrics.csv`の集計値ではなく、元の比較スコアが含まれる`authentication.csv`を使います。

```powershell
# exp01の認証結果を評価
python src\evaluate.py 1

# 入出力CSVを指定
python src\evaluate.py 1 --input experiments\exp01\results\authentication.csv --output experiments\exp01\results\metrics.csv

# ROC図の保存先を指定
python src\evaluate.py 1 --plot-output experiments\exp01\results\roc_exp01.png
```

