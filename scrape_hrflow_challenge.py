import os
import requests
from bs4 import BeautifulSoup

def main():
    project_dir = "/Users/ayan/Programs/HrFlow_project"
    data_dir = os.path.join(project_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    })

    # 1. Login to ENS Challenge Data
    login_url = "https://challengedata.ens.fr/login/"
    res = session.get(login_url)
    soup = BeautifulSoup(res.text, 'html.parser')
    csrf_token = soup.find('input', {'name': 'csrfmiddlewaretoken'}).get('value')

    print("[Login] Authenticating as ayanmitra...")
    login_res = session.post(login_url, data={
        'csrfmiddlewaretoken': csrf_token,
        'username': 'ayanmitra',
        'password': 'xZ.bUKjFQw.4k95'
    }, headers={'Referer': login_url})
    
    print(f"[Login] Response status: {login_res.status_code}")

    # 2. Fetch Challenge 164 Page
    ch_url = "https://challengedata.ens.fr/participants/challenges/164/"
    res_ch = session.get(ch_url)
    soup_ch = BeautifulSoup(res_ch.text, 'html.parser')
    
    print("\n" + "="*70)
    print("CHALLENGE 164 SPECIFICATIONS & DETAILS")
    print("="*70)
    
    text = soup_ch.get_text(separator="\n", strip=True)
    lines = [l for l in text.split('\n') if len(l) > 3]
    for line in lines:
        if any(k in line.lower() for k in ['metric', 'score', 'benchmark', 'input', 'output', 'goal', 'data', 'download', 'submission']):
            print(f"  • {line}")

    # 3. Discover download links for Challenge 164
    download_links = {}
    for a in soup_ch.find_all('a', href=True):
        href = a['href']
        if '/download/' in href:
            filename = href.split('/')[-1]
            full_url = f"https://challengedata.ens.fr{href}" if href.startswith('/') else href
            download_links[filename] = full_url

    print(f"\n[Data] Discovered {len(download_links)} download files:")
    for fname, durl in download_links.items():
        print(f"  • {fname} -> {durl}")

    # 4. Download files
    for fname, durl in download_links.items():
        target_path = os.path.join(data_dir, f"{fname}.csv" if not fname.endswith(('.csv', '.zip', '.parquet')) else fname)
        if not os.path.exists(target_path):
            print(f"[Download] Downloading {fname} to {target_path}...")
            r_file = session.get(durl, stream=True)
            if r_file.status_code == 200:
                with open(target_path, 'wb') as f:
                    for chunk in r_file.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"[Download] Saved {target_path} ({os.path.getsize(target_path)/1024/1024:.2f} MB)")
            else:
                print(f"[ERROR] Failed to download {fname}, status: {r_file.status_code}")
        else:
            print(f"[Download] {target_path} already exists ({os.path.getsize(target_path)/1024/1024:.2f} MB)")

if __name__ == "__main__":
    main()
