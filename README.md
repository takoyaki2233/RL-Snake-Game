# Snake 共用環境

`game.py` 提供共用的 Gymnasium 環境，`play.py` 提供 Pygame 渲染與人工遊玩，`plot.py` 讀取逐局分數 CSV。
DQN 與 Q-Learning 的訓練程式各自負責觀測編碼、獎勵設定和訓練參數。

## Python 環境與安裝

建議使用 **Python 3.13**，已在 Windows 的 Python 3.13.14 環境通過測試。
目前使用的 Pygame 2.6.1 沒有適用於 Windows / Python 3.14 的預編譯套件，請使用 Python 3.13 建立虛擬環境。

安裝 Python 3.13 後，在專案資料夾執行（Windows PowerShell）：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install gymnasium numpy pygame matplotlib
```

以下 `python` 指令皆在啟用此虛擬環境後執行，也可直接用 `.\.venv\Scripts\python.exe` 取代 `python`。
DQN 需要的 Stable-Baselines3 安裝方式見下方「DQN 訓練、繪圖與展示」。

## 接口

```python
from game import SnakeGame, STRAIGHT, TURN_RIGHT, TURN_LEFT

env = SnakeGame(
    width=5, height=5,
    render_mode=None,
    time_out=100,
    rewards={"move": -0.01, "food": 10.0, "death": -10.0, "win": 20.0},
)
try:
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(STRAIGHT)
finally:
    env.close()
```

- 建立 `SnakeGame` 時須明確傳入 `width`、`height`、`render_mode`、`time_out` 和 `rewards`。`render_mode=None` 關閉自動渲染。
- `action_space` 是 `Discrete(3)`，`0` 直走、`1` 右轉、`2` 左轉，方向依畫面座標計算。
- 使用 `reset()` 開局。死亡或填滿棋盤回傳 `terminated=True`，連續 `time_out` 步未吃食物回傳 `truncated=True`。兩者皆須在下一步前重新開局。`time_out=None` 關閉逾時。
- `info["score"]` 是本局吃到的食物數。`info` 也包含 `ate_food` 和 `reason`，後者為 `None`、`"death"`、`"win"` 或 `"time_out"`。1×1 棋盤開局已填滿，第一步回傳勝利。
- `rewards` 須提供 `move`、`food`、`death` 和 `win` 四項獎勵。逾時當步給移動獎勵。
- `reset(seed=...)` 設定 Gymnasium 的亂數種子，`reset()` 延續亂數序列。
- `render_mode="human"` 在 `reset()` 和 `step()` 時顯示棋盤。關窗或 Esc 後可用 `env.unwrapped.window_closed` 讓回放迴圈退出。

## 觀察資料

每次回傳的 `obs` 包含四個獨立的 NumPy 陣列，構成固定形狀的 `spaces.Dict`。

| 欄位 | 形狀 | 內容 |
| --- | --- | --- |
| `snake` | `(width * height * 2,)` | 從蛇頭到蛇尾依序排列的 `x, y`。用 `.reshape(-1, 2)` 還原座標對，剩餘位置以 `(-1, -1)` 補齊。 |
| `food` | `(2,)` | 食物的 `(x, y)`，棋盤填滿時為 `(-1, -1)`。 |
| `direction` | `(2,)` | 目前方向 `(dx, dy)`。 |
| `steps_since_food` | `(1,)` | 連續未吃到食物的步數。 |

棋盤尺寸和逾時上限可從 `env.unwrapped` 取得。DQN 在 `dqn.py` 使用 Gymnasium `ObservationWrapper` 編碼觀測。Q-Learning 在 `q-learn.py` 使用 `encode()` 將觀測轉成 Q 表的鍵，訓練和回放共用同一套編碼。

## 人工遊玩與驗證

`game.py` 使用 Gymnasium 和 NumPy。人工遊玩需 Pygame，繪圖測試需 Matplotlib。

```bash
python play.py
python -m unittest -v
```

人工模式方向鍵走一步，反方向忽略；R 重開，Esc 或關窗退出。
AI 渲染不接收方向鍵或 R，避免干擾訓練。

無實際螢幕的渲染測試可用：

```bash
SDL_VIDEODRIVER=dummy python -m unittest -v
```

未安裝 Pygame 時只有渲染測試會跳過。Pygame 顯示視窗為單一共用資源，
目前只支援同一時間顯示一個環境；可以同時建立多個靜默環境。

## DQN 訓練、繪圖與展示

```bash
python -m pip install stable-baselines3 pygame matplotlib
python dqn.py
```

訓練時，`dqn.py` 會在每局結束後立即印出分數。訓練完成後，一次寫入 `DQN_episodes.csv`，儲存 `DQN.zip`，並同時開啟 Tk 曲線圖與 Pygame 回放視窗。
回放速度上限為每秒 15 幀，每局結束會自動開下一局。按 Esc 或關閉遊戲視窗即可結束回放。曲線圖可獨立關閉。
重新觀看時，在專案資料夾執行 `python dqn.py play`，即可載入現有的 `DQN.zip` 開啟回放。
訓練步數與超參數可在 `dqn.py` 上方調整 `TRAIN_STEPS` 和 `DQN_PARAMS`。

## Q-Learning 訓練與回放

```bash
python q-learn.py train
python q-learn.py play
```

每次訓練都從空 Q 表開始，預設使用種子 42 訓練 2,000,000 步。訓練正常結束後才覆寫目前資料夾的 `QL_episodes.csv` 和 `q_table.json`。訓練步數和種子可在 `q-learn.py` 上方調整。

回放會讀取目前資料夾的 `q_table.json` 並開啟 Pygame 視窗。每局結束後自動開下一局，直到按 Esc 或關窗。回放期間關閉探索與學習。

預設棋盤為 5×5，連續 50 步未吃到食物即逾時。每個狀態用七個 0 或 1 表示，依序記錄前、右、左是否有碰撞危險，以及食物是否在前、後、右、左。移動、吃食物、死亡、勝利的獎勵依序為 −0.01、10、−10、20。

調參版的初始 Q 值為 5，學習率為 0.01，折扣因子為 0.99。探索率從 0.5 開始，每步減少 `1 / (EPSILON_DECAY_SCALE * TRAIN_STEPS)`，最低為 0.15。預設衰減係數為 0.4，訓練 200 萬步時，探索率在前 28 萬步後降至下限。

## 訓練曲線與逐局分數

`python plot.py` 讀取目前資料夾中已有的 `DQN_episodes.csv` 和 `QL_episodes.csv`，並開啟可縮放的 Tk 曲線圖視窗。兩份資料都存在時會畫在同一張圖上。也可傳入指定的 CSV 路徑。
圖上顯示最近 100 局的移動平均。前 99 局用當時已完成的所有回合計算平均。

### 共用的逐局資料格式

```csv
episode,training_steps,score
1,8,1
2,12,0
3,25,3
```

每個完成的訓練回合寫一列。`episode` 從 1 開始，`training_steps` 是該局結束時的累計環境步數，`score` 取自 `info["score"]`，表示本局吃到的食物數。
DQN 與 Q-Learning 可各自調整超參數與訓練步數。圖上的橫軸是各自的累計訓練步數，縱軸是每局分數的移動平均。
