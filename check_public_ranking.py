import requests
from bs4 import BeautifulSoup
import pandas as pd

def check_ranking():
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    })

    login_url = "https://challengedata.ens.fr/login/"
    res = session.get(login_url)
    soup = BeautifulSoup(res.text, 'html.parser')
    csrf_token = soup.find('input', {'name': 'csrfmiddlewaretoken'}).get('value')

    session.post(login_url, data={
        'csrfmiddlewaretoken': csrf_token,
        'username': 'ayanmitra',
        'password': 'xZ.bUKjFQw.4k95'
    }, headers={'Referer': login_url})

    rank_url = "https://challengedata.ens.fr/participants/challenges/166/ranking/public"
    res_rank = session.get(rank_url)
    soup_r = BeautifulSoup(res_rank.text, 'html.parser')

    tables = soup_r.find_all('table')
    for idx, table in enumerate(tables):
        rows = []
        for tr in table.find_all('tr'):
            cols = [td.get_text(strip=True) for td in tr.find_all(['th', 'td'])]
            if cols:
                rows.append(cols)
        df = pd.DataFrame(rows)
        print(f"\n--- PUBLIC LEADERBOARD TABLE ---")
        print(df.to_string())

        # Check if ayanmitra is in table
        for r_idx, row in df.iterrows():
            row_str = " ".join([str(c) for c in row.values])
            if "ayanmitra" in row_str.lower():
                print(f"\n>>> FOUND AYANMITRA AT RANKING ROW {r_idx}: {row_str}")

if __name__ == "__main__":
    check_ranking()
