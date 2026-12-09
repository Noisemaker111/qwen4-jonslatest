"""One-time Colab CLI login without a terminal: runs `colab --auth=oauth2 usage`, writes the consent URL to
colab/auth_url.txt, waits for the authorization code in colab/auth_code.txt and feeds it to the CLI.
usage: python colab/auth.py   (background; then approve the URL in the browser and save the code)"""
import os, re, subprocess, sys, time

here = os.path.dirname(os.path.abspath(__file__))
colab = os.path.join(here, '..', 'tools', 'venv', 'Scripts', 'colab.exe')
code_file = os.path.join(here, 'auth_code.txt')
if os.path.exists(code_file):
    os.remove(code_file)
p = subprocess.Popen([colab, '--auth=oauth2', 'usage'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, encoding='utf-8', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
buf = ''
while True:
    ch = p.stdout.read(1)
    if not ch:
        break
    buf += ch
    m = re.search(r'(https://accounts\.google\.com/\S+)', buf)
    if m and 'authorization code' in buf[m.end():]:
        open(os.path.join(here, 'auth_url.txt'), 'w').write(m.group(1))
        break
for _ in range(1800):
    if os.path.exists(code_file) and open(code_file).read().strip():
        break
    time.sleep(1)
p.stdin.write(open(code_file).read().strip() + '\n'); p.stdin.flush()
print(buf + p.stdout.read())
sys.exit(p.wait())
