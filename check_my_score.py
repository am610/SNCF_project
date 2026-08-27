import requests
from bs4 import BeautifulSoup
import pandas as pd

def check_score():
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

    sub_url = "https://challengedata.ens.fr/participants/challenges/166/submissions"
    res_sub = session.get(sub_url)
    print("--- SUBMISSIONS PAGE ---")
    soup_s = BeautifulSoup(res_sub.text, 'html.parser')
    tables = soup_s.find_all('table')
    for idx, t in enumerate(tables):
        rows = []
        for tr in t.find_all('tr'):
            cols = [td.get_text(strip=True) for td in tr.find_all(['th', 'td'])]
            if cols:
                rows.append(cols)
        df = pd.DataFrame(rows)
        print(f"Table {idx}:")
        print(df.to_string())

if __name__ == "__main__":
    check_score()
