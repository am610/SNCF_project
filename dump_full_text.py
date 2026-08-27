from bs4 import BeautifulSoup

with open("challenge_166_page.html", "r", encoding="utf-8") as f:
    soup = BeautifulSoup(f.read(), "html.parser")

# Get text of main div
main_content = soup.find("div", {"class": "container"})
if not main_content:
    main_content = soup.body

print(soup.get_text(separator="\n", strip=True))
