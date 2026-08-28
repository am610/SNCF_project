import os
import requests
from bs4 import BeautifulSoup

def submit_final():
    file_path = "/Users/ayan/Programs/SNCF_project/submission.csv"
    if not os.path.exists(file_path):
        print(f"[ERROR] File {file_path} not found.")
        return

    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    })

    login_url = "https://challengedata.ens.fr/login/"
    res = session.get(login_url)
    soup = BeautifulSoup(res.text, 'html.parser')
    csrf_token = soup.find('input', {'name': 'csrfmiddlewaretoken'}).get('value')

    print("[Submit] Logging in as ayanmitra...")
    session.post(login_url, data={
        'csrfmiddlewaretoken': csrf_token,
        'username': 'ayanmitra',
        'password': 'xZ.bUKjFQw.4k95'
    }, headers={'Referer': login_url})

    submit_url = "https://challengedata.ens.fr/participants/challenges/166/submit/"
    res_sub_page = session.get(submit_url)
    if res_sub_page.status_code != 200:
        print(f"[ERROR] Submit page status: {res_sub_page.status_code}")
        return

    soup_sub = BeautifulSoup(res_sub_page.text, 'html.parser')
    csrf_sub = soup_sub.find('input', {'name': 'csrfmiddlewaretoken'}).get('value')

    print(f"[Submit] Submitting optimized submission.csv (OOF MAE 0.6370)...")
    with open(file_path, 'rb') as f:
        files = {
            'y_test_csv_file': ('submission.csv', f, 'text/csv')
        }
        data = {
            'csrfmiddlewaretoken': csrf_sub,
            'method': 'Top-10 Optimized Multi-GBDT Ensemble with Nelder-Mead Asymmetric Thresholds',
            'parameters': '54 Spatial Kinematics, Station-Time Interactions, Nelder-Mead Threshold Optimization'
        }
        res_post = session.post(submit_url, data=data, files=files, headers={'Referer': submit_url})

    print(f"[Submit] Response status: {res_post.status_code}")
    
    # Check submissions page
    res_sub_check = session.get("https://challengedata.ens.fr/participants/challenges/166/submissions")
    soup_c = BeautifulSoup(res_sub_check.text, 'html.parser')
    text = soup_c.get_text(separator="\n", strip=True)
    print("\n--- SUBMISSION STATUS CHECK ---")
    for line in text.split('\n'):
        if any(k in line.lower() for k in ['score', 'submission', '0.', 'status', 'valid', 'optuna', 'top-10', 'thresholds']):
            print(line)

if __name__ == "__main__":
    submit_final()
