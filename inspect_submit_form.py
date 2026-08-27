import requests
from bs4 import BeautifulSoup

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

res_sub = session.get("https://challengedata.ens.fr/participants/challenges/166/submit")
soup_sub = BeautifulSoup(res_sub.text, 'html.parser')

print("--- FORMS FOUND ---")
forms = soup_sub.find_all('form')
for f in forms:
    print(f"Action: {f.get('action')}, Method: {f.get('method')}, Enctype: {f.get('enctype')}")
    for inp in f.find_all(['input', 'button', 'select', 'textarea']):
        print(f"  Input: name={inp.get('name')}, type={inp.get('type')}, value={inp.get('value')}")
