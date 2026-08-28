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

res_ch = session.get("https://challengedata.ens.fr/participants/challenges/166/")
soup_c = BeautifulSoup(res_ch.text, 'html.parser')

print("--- ALL LINKS ON CHALLENGE 166 PAGE ---")
for a in soup_c.find_all('a', href=True):
    print(f"Text: '{a.text.strip()}' -> Href: '{a['href']}'")
