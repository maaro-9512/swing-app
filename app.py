"""
スウィング候補スクリーナー(Streamlitアプリ)

- 株価取得(yfinance)→ 指標計算 → 5条件で判定 → チャート表示 → Claudeが日本語で解説
- 売買の推奨ではなく、情報整理のためのツールです。投資助言ではありません。

起動(自分のPCで試す場合):
    pip install streamlit yfinance pandas anthropic
    streamlit run app.py

Secrets(公開時は管理画面で設定。ローカルは .streamlit/secrets.toml):
    ANTHROPIC_API_KEY = "sk-ant-..."
    APP_PASSWORD = "あなた専用の合言葉"   # AI解説の利用に必要(APIの課金を守るため)
"""

import io
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="スウィング候補スクリーナー", page_icon="📈", layout="centered")

MODEL = "claude-sonnet-5-5"

PRESET = {
    "7203": "トヨタ", "6758": "ソニーG", "9984": "ソフトバンクG",
    "8035": "東京エレクトロン", "6861": "キーエンス", "9432": "NTT",
    "8306": "三菱UFJ", "6098": "リクルート", "4063": "信越化学",
    "7974": "任天堂", "9983": "ファストリ", "6501": "日立",
    "8316": "三井住友FG", "8411": "みずほFG", "8058": "三菱商事",
    "8031": "三井物産", "8001": "伊藤忠", "9433": "KDDI",
    "9434": "ソフトバンク", "6367": "ダイキン", "6954": "ファナック",
    "6594": "ニデック", "6902": "デンソー", "7267": "ホンダ",
    "7741": "HOYA", "4502": "武田薬品", "4568": "第一三共",
    "4519": "中外製薬", "4661": "オリエンタルランド", "2914": "JT",
    "8766": "東京海上", "8591": "オリックス", "6857": "アドバンテスト",
    "6146": "ディスコ", "6920": "レーザーテック", "4543": "テルモ",
    "6981": "村田製作所", "6762": "TDK", "7011": "三菱重工",
    "7012": "川崎重工", "7013": "IHI", "5401": "日本製鉄",
    "5108": "ブリヂストン", "3382": "セブン&アイ", "2802": "味の素",
    "4452": "花王", "8802": "三菱地所", "9020": "JR東日本",
    "9022": "JR東海", "6723": "ルネサス", "6301": "コマツ",
    "8053": "住友商事", "8002": "丸紅", "7751": "キヤノン",
    "6503": "三菱電機", "4755": "楽天G", "9201": "JAL",
    "4689": "LINEヤフー",
}


# ---------- 設定値の取得 ----------
def get_secret(name: str):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


# ---------- データ取得 ----------
CHUNK = 100  # 1回の取得で扱う銘柄数
TSE_LIST_URL = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xlsx"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


@st.cache_data(ttl=86400, show_spinner=False)
def load_tse_list() -> pd.DataFrame:
    """JPXの東証上場銘柄一覧から、内国株式(プライム/スタンダード/グロース)を返す。"""
    r = requests.get(TSE_LIST_URL, headers=UA, timeout=30)
    r.raise_for_status()
    df = pd.read_excel(io.BytesIO(r.content), dtype=str)

    def find(keyword):
        cols = [c for c in df.columns if keyword in str(c)]
        return cols[0] if cols else None

    code_col, name_col, market_col = find("コード"), find("銘柄名"), find("市場")
    if code_col is None or market_col is None:
        raise RuntimeError(f"列が見つかりません: {list(df.columns)}")
    # 「コード」は33業種コードなどにも含まれるので、先頭の列(銘柄コード)を使う
    code_col = [c for c in df.columns if str(c).strip() == "コード"] or [code_col]
    code_col = code_col[0]

    out = pd.DataFrame(
        {
            "code": df[code_col].astype(str).str.strip().str.upper(),
            "name": df[name_col] if name_col else "",
            "market": df[market_col].astype(str),
        }
    )
    out = out[out["market"].str.contains("内国株式")]
    out = out[out["code"].str.fullmatch(r"[0-9A-Z]{4}")].drop_duplicates("code")
    out["market"] = out["market"].str.extract(r"(プライム|スタンダード|グロース)")[0].fillna("その他")
    return out.sort_values("code").reset_index(drop=True)


@st.cache_data(ttl=10800, show_spinner=False)
def fetch_chunk(codes: tuple) -> dict:
    """{コード: 日足DataFrame}。3時間キャッシュ。失敗時は例外(失敗はキャッシュされない)。"""
    tickers = [c + ".T" for c in codes]
    raw = None
    for attempt in range(3):
        try:
            raw = yf.download(
                tickers, period="1y", interval="1d", group_by="ticker",
                auto_adjust=True, threads=True, progress=False,
            )
            if raw is not None and not raw.empty:
                break
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    if raw is None or raw.empty:
        raise RuntimeError("株価を取得できませんでした")
    out = {}
    for t in tickers:
        try:
            d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(d) >= 100:
                out[t[:-2]] = d
        except Exception:
            continue
    return out


def drop_unfinished(df: pd.DataFrame) -> pd.DataFrame:
    """取引時間中なら、未確定の今日の足を除く。"""
    now = datetime.now(ZoneInfo("Asia/Tokyo"))
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 30):
        return df.iloc[:-1]
    return df


# ---------- 指標と判定 ----------
def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    diff = close.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def add_indicators(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df.copy()
    df["SMA_S"] = df["Close"].rolling(p["sma_s"]).mean()
    df["SMA_L"] = df["Close"].rolling(p["sma_l"]).mean()
    df["RSI"] = calc_rsi(df["Close"])
    df["VOL_RATIO"] = df["Volume"] / df["Volume"].rolling(20).mean()
    df["TURNOVER"] = (df["Close"] * df["Volume"]).rolling(20).mean()
    return df


def evaluate(df: pd.DataFrame, p: dict):
    """最新日の指標と、5条件の判定を返す。計算できなければ None。"""
    if len(df) < p["sma_l"] + 10:
        return None
    last, prev = df.iloc[-1], df.iloc[-6]
    need = ["SMA_S", "SMA_L", "RSI", "VOL_RATIO", "TURNOVER"]
    if last[need].isna().any() or pd.isna(prev["SMA_S"]):
        return None
    if last["TURNOVER"] < p["min_turnover"] * 1e8:
        return None  # 流動性が低すぎる銘柄は除外
    flags = {
        "株価>短期線": last["Close"] > last["SMA_S"],
        "短期線が上向き": last["SMA_S"] > prev["SMA_S"],
        "短期線>長期線": last["SMA_S"] > last["SMA_L"],
        "RSI範囲内": p["rsi_min"] <= last["RSI"] <= p["rsi_max"],
        "出来高増加": last["VOL_RATIO"] >= p["vol_ratio"],
    }
    return {
        "日付": df.index[-1].strftime("%Y-%m-%d"),
        "終値": round(float(last["Close"]), 1),
        "RSI": round(float(last["RSI"]), 1),
        "出来高倍率": round(float(last["VOL_RATIO"]), 2),
        "5日騰落率(%)": round(float((last["Close"] / prev["Close"] - 1) * 100), 2),
        "条件数": int(sum(flags.values())),
        "未達の条件": "、".join(k for k, v in flags.items() if not v) or "なし",
    }


def run_screening(codes: list[str], names: dict, markets: dict, p: dict,
                  skip_unfinished: bool, progress=None):
    """銘柄を CHUNK ごとに取得して判定。候補になりうる(3条件以上)銘柄の株価だけ保持する。"""
    codes = sorted(set(codes))
    chunks = [codes[i : i + CHUNK] for i in range(0, len(codes), CHUNK)]
    rows, kept, n_ok, failed = [], {}, 0, 0
    for k, ch in enumerate(chunks):
        try:
            prices = fetch_chunk(tuple(ch))
        except Exception:
            failed += len(ch)
            prices = {}
        n_ok += len(prices)
        for code, df in prices.items():
            if skip_unfinished:
                df = drop_unfinished(df)
            res = evaluate(add_indicators(df, p), p)
            if res:
                row = {"コード": code, "銘柄": names.get(code, code), **res}
                if markets:
                    row["市場"] = markets.get(code, "")
                rows.append(row)
                if res["条件数"] >= 3:
                    kept[code] = df
        if progress is not None:
            progress.progress((k + 1) / len(chunks), text=f"取得・判定中 {k + 1}/{len(chunks)}")
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values(["条件数", "出来高倍率"], ascending=False).reset_index(drop=True)
    return table, kept, n_ok, failed


# ---------- AI解説 ----------
def get_news_titles(code: str, limit: int = 3) -> list[str]:
    try:
        items = yf.Ticker(code + ".T").news or []
        titles = []
        for it in items[:limit]:
            t = it.get("title") or it.get("content", {}).get("title")
            if t:
                titles.append(t)
        return titles
    except Exception:
        return []


def explain_with_ai(records: list[dict]) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=get_secret("ANTHROPIC_API_KEY"))
    prompt = f"""以下は、株価データからコードで機械的に抽出したスウィングトレードの候補銘柄です。
数値は計算済みで正確です。

{records}

各銘柄について、日本語で次の3点を簡潔にまとめてください。
1. いまの状況(トレンド・勢い・出来高の読み取り)
2. 注意点・リスク(ダマシになりやすい点。ニュースがあれば触れる)
3. 確認すべきこと(決算日、直近高値、損切りを置く目安の考え方など)

ルール:
- 「買うべき」「上がる」などの断定や売買推奨はしない
- 渡されたデータにない数字や事実は作らない
- 最後に全体の注意書きを1行つける
"""
    resp = client.messages.create(
        model=MODEL, max_tokens=2000, messages=[{"role": "user", "content": prompt}]
    )
    return resp.content[0].text


# ---------- 画面 ----------
st.title("📈 スウィング候補スクリーナー")
st.caption("情報整理のためのツールです。売買の推奨ではなく、投資助言ではありません。")

names, markets = PRESET, {}
with st.expander("対象銘柄", expanded=False):
    mode = st.radio("銘柄の選び方", ["主要58銘柄", "東証全銘柄", "コードを入力"], horizontal=True)
    if mode == "主要58銘柄":
        codes = list(PRESET.keys())
    elif mode == "東証全銘柄":
        try:
            tse = load_tse_list()
        except Exception as e:
            tse = pd.DataFrame(columns=["code", "name", "market"])
            st.error(f"銘柄リストを取得できませんでした: {e}")
        sel = st.multiselect(
            "市場", ["プライム", "スタンダード", "グロース"], default=["プライム", "スタンダード", "グロース"]
        )
        sub = tse[tse["market"].isin(sel)]
        codes = sub["code"].tolist()
        names = dict(zip(sub["code"], sub["name"]))
        markets = dict(zip(sub["code"], sub["market"]))
        st.write(f"対象: {len(codes)}銘柄")
        if len(codes) > 300:
            st.caption("初回は株価の取得に10〜30分かかります。途中で切れても、もう一度実行すると取得済みの分は"
                       "再利用して続きから進みます。実行中は画面を点けたままにしてください。")
    else:
        text = st.text_area("証券コードをカンマか改行で区切って入力(例: 7203, 6758, 285A)", "7203, 6758, 9984")
        codes = [c.strip().upper() for c in text.replace("\n", ",").split(",") if c.strip()]
        codes = [c for c in codes if len(c) == 4][:100]
        if len(codes) == 0:
            st.warning("4桁のコードを入力してください。")

with st.expander("条件設定", expanded=False):
    c1, c2 = st.columns(2)
    sma_s = c1.number_input("短期線(日)", 5, 100, 25)
    sma_l = c2.number_input("長期線(日)", 20, 200, 75)
    rsi_min, rsi_max = st.slider("RSIの範囲", 0, 100, (40, 60))
    vol_ratio = st.slider("出来高倍率(20日平均比)の下限", 0.5, 3.0, 1.2, 0.1)
    min_turnover = st.number_input("最低売買代金(億円/20日平均)", 0.0, 100.0, 1.0, 0.5)
    min_match = st.selectbox("表示する条件", ["5条件すべて", "4条件以上", "3条件以上"])
    skip_unfinished = st.checkbox("取引時間中は前日までの確定データで判定", value=True)

params = dict(
    sma_s=int(sma_s), sma_l=int(sma_l), rsi_min=rsi_min, rsi_max=rsi_max,
    vol_ratio=vol_ratio, min_turnover=min_turnover,
)
threshold = {"5条件すべて": 5, "4条件以上": 4, "3条件以上": 3}[min_match]

if st.button("スクリーニング実行", type="primary", width="stretch", disabled=not codes):
    bar = st.progress(0, text="準備中...")
    table, kept, n_ok, failed = run_screening(codes, names, markets, params, skip_unfinished, bar)
    bar.empty()
    st.session_state["result"] = (table, kept, n_ok, failed, len(codes), threshold, params)
    st.session_state.pop("ai_text", None)

if "result" in st.session_state:
    table, prices, n_ok, failed, n_req, thr, used = st.session_state["result"]
    st.write(f"取得できた銘柄: {n_ok} / {n_req}")
    if failed:
        st.warning(f"{failed}銘柄は取得に失敗しました(Yahoo側の制限など)。"
                   "少し待ってもう一度実行すると、失敗分だけ再取得します。")
    shown = table[table["条件数"] >= thr] if not table.empty else table

    if shown.empty:
        st.info("条件に合う銘柄はありませんでした。「条件設定」で表示条件を「4条件以上」にすると、惜しい銘柄が見られます。")
    else:
        st.subheader(f"候補 {len(shown)}銘柄")
        st.dataframe(shown, width="stretch", hide_index=True)

        pick = st.selectbox(
            "チャートを見る銘柄",
            shown["コード"].tolist(),
            format_func=lambda c: f"{c} {names.get(c, '')}",
        )
        d = add_indicators(prices[pick], used).tail(120)
        chart = d[["Close", "SMA_S", "SMA_L"]].rename(
            columns={"Close": "終値", "SMA_S": f"{used['sma_s']}日線", "SMA_L": f"{used['sma_l']}日線"}
        )
        st.line_chart(chart)

        st.subheader("AI解説")
        pw_set = get_secret("APP_PASSWORD")
        if not pw_set or not get_secret("ANTHROPIC_API_KEY"):
            st.caption("AI解説を使うには、Secretsに ANTHROPIC_API_KEY と APP_PASSWORD を設定してください。")
        else:
            pw = st.text_input("合言葉", type="password")
            with_news = st.checkbox("ニュース見出しも渡す(少し時間がかかります)")
            if st.button("上位の候補をAIに解説させる", width="stretch"):
                if pw != pw_set:
                    st.error("合言葉が違います。")
                else:
                    top = shown.head(5).to_dict("records")
                    if with_news:
                        for r in top:
                            r["ニュース"] = get_news_titles(r["コード"])
                    with st.spinner("解説を作成中..."):
                        try:
                            st.session_state["ai_text"] = explain_with_ai(top)
                        except Exception as e:
                            st.error(f"AI解説に失敗しました: {e}")
            if "ai_text" in st.session_state:
                st.markdown(st.session_state["ai_text"])

st.divider()
st.caption("データはyfinance(無料・遅延や欠損あり)です。実際の売買前に証券会社の画面で確認してください。")
