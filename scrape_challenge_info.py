import os
import sys
import requests
from bs4 import BeautifulSoup

def main():
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    })

    login_url = "https://challengedata.ens.fr/login/"
    res = session.get(login_url)
    if res.status_code != 200:
        print(f"Failed to load login page: {res.status_code}")
        return

    soup = BeautifulSoup(res.text, 'html.parser')
    csrf_input = soup.find('input', {'name': 'csrfmiddlewaretoken'})
    if not csrf_input:
        print("CSRF token not found")
        return
    csrf_token = csrf_input.get('value')
    print(f"Got CSRF token: {csrf_token[:10]}...")

    passwords_to_try = ["xZ.bUKjFQw.4k95", "xZ.bUKjFQw\\.4k95"]
    logged_in = False

    for pwd in passwords_to_try:
        payload = {
            'csrfmiddlewaretoken': csrf_token,
            'username': 'ayanmitra',
            'password': pwd
        }
        headers = {
            'Referer': login_url
        }
        res_post = session.post(login_url, data=payload, headers=headers)
        print(f"Tried password '{pwd}': Status {res_post.status_code}, URL {res_post.url}")
        
        if "login" not in res_post.url and res_post.status_code == 200:
            print("Successfully logged in!")
            logged_in = True
            break
        elif res_post.status_code == 302:
            print("Redirected! Checking session...")
            logged_in = True
            break

    if not logged_in:
        print("Could not log in.")
        return

    # Now access challenge 166
    challenge_url = "https://challengedata.ens.fr/participants/challenges/166/"
    res_ch = session.get(challenge_url)
    print(f"Challenge page status: {res_ch.status_code}")

    with open("challenge_166_page.html", "w", encoding="utf-8") as f:
        f.write(res_ch.text)

    soup_ch = BeautifulSoup(res_ch.text, 'html.parser')

    # Find download links
    print("\n--- Download Links Found ---")
    download_links = []
    for a in soup_ch.find_all('a', href=True):
        href = a['href']
        text = a.get_text(strip=True)
        if 'download' in href.lower() or 'file' in href.lower() or 'data' in href.lower() or 'csv' in href.lower() or 'zip' in href.lower() or 'parquet' in href.lower():
            full_url = href if href.startswith('http') else "https://challengedata.ens.fr" + href
            print(f"{text}: {full_url}")
            download_links.append((text, full_url))

    # Also list all links on the page to be sure
    print("\n--- All Links on Page ---")
    for a in soup_ch.find_all('a', href=True):
        href = a['href']
        text = a.get_text(strip=True)
        if text:
            print(f"{text} -> {href}")

if __name__ == '__main__':
    main()
