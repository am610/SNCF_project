from bs4 import BeautifulSoup
import pandas as pd

def parse_leaderboard():
    with open("public_leaderboard.html", "r", encoding="utf-8") as f:
        html = f.read()

    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")

    print(f"Found {len(tables)} tables on leaderboard page.")
    for idx, table in enumerate(tables):
        print(f"\n--- TABLE {idx} ---")
        rows = []
        for tr in table.find_all("tr"):
            cols = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
            if cols:
                rows.append(cols)
        df = pd.DataFrame(rows)
        print(df.head(25).to_string())

if __name__ == "__main__":
    parse_leaderboard()
