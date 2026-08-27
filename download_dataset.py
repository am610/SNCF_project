import os
import requests
from bs4 import BeautifulSoup

def download_data():
    data_dir = "/Users/ayan/Programs/SNCF_project/data"
    os.makedirs(data_dir, exist_ok=True)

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

    files = {
        "x_train.csv": "https://challengedata.ens.fr/participants/challenges/166/download/x-train",
        "y_train.csv": "https://challengedata.ens.fr/participants/challenges/166/download/y-train",
        "x_test.csv": "https://challengedata.ens.fr/participants/challenges/166/download/x-test",
        "y_sample.csv": "https://challengedata.ens.fr/participants/challenges/166/download/random-submission-example",
    }

    for filename, url in files.items():
        filepath = os.path.join(data_dir, filename)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            print(f"{filename} already exists ({os.path.getsize(filepath)} bytes). Skipping download.")
            continue

        print(f"Downloading {filename} from {url}...")
        r = session.get(url, stream=True)
        if r.status_code == 200:
            with open(filepath, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Saved {filename} ({os.path.getsize(filepath)} bytes).")
        else:
            print(f"Failed to download {filename}: Status {r.status_code}")

    # Fetch leaderboard
    lb_url = "https://challengedata.ens.fr/participants/challenges/166/ranking/public"
    r_lb = session.get(lb_url)
    if r_lb.status_code == 200:
        with open("public_leaderboard.html", "w", encoding="utf-8") as f:
            f.write(r_lb.text)
        print("Saved public_leaderboard.html")

if __name__ == "__main__":
    download_data()
