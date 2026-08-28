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

# Check challenge page
res_ch = session.get("https://challengedata.ens.fr/participants/challenges/166")
print(f"Challenge 166 main page status: {res_ch.status_code}, final URL: {res_ch.url}")
soup_c = BeautifulSoup(res_ch.text, 'html.parser')

for a in soup_c.find_all('a', href=True):
    if 'submit' in a['href'].lower():
        print(f"Submit link found: {a.text.strip()} -> {a['href']}")
