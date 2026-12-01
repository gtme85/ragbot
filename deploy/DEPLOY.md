# Деплой на VPS (Debian 13)

Итог: `https://<IP-через-дефисы>.sslip.io` → Caddy (HTTPS) → API в Docker. Трейсы — в Langfuse Cloud.

## 0. Проверить сервер

```bash
ssh root@SERVER_IP
cat /etc/debian_version     # 13.x
free -h                     # нужно ≥ 1 ГБ свободной памяти (бот ~300–500 МБ + Caddy ~30 МБ)
df -h /                     # ≥ 5 ГБ свободно
```

## 1. Пользователь для деплоя (не работаем от root)

```bash
adduser --disabled-password --gecos "" deploy
usermod -aG sudo deploy
mkdir -p /home/deploy/.ssh && cp ~/.ssh/authorized_keys /home/deploy/.ssh/
chown -R deploy:deploy /home/deploy/.ssh && chmod 700 /home/deploy/.ssh
passwd deploy               # пароль для sudo
```

Проверь вход `ssh deploy@SERVER_IP` в **новом** окне, не закрывая старое.

## 2. Базовая защита

```bash
sudo apt update && sudo apt -y upgrade
sudo apt -y install ufw unattended-upgrades git curl
sudo ufw allow OpenSSH && sudo ufw allow 80/tcp && sudo ufw allow 443/tcp && sudo ufw allow 443/udp
sudo ufw enable
sudo dpkg-reconfigure -plow unattended-upgrades      # автоустановка обновлений безопасности
```

Вход по паролю через SSH лучше выключить: в `/etc/ssh/sshd_config` поставить
`PasswordAuthentication no` и `PermitRootLogin prohibit-password`, затем `sudo systemctl restart ssh`.

Важно: Docker сам открывает опубликованные порты в обход ufw. Поэтому API в
`docker-compose.prod.yml` порт наружу не публикует — снаружи доступны только 80/443 у Caddy.

## 3. Docker

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker deploy
exit                         # перелогиниться, чтобы группа docker применилась
ssh deploy@SERVER_IP
docker run --rm hello-world
```

## 4. Код (приватный репозиторий → deploy key только на чтение)

```bash
ssh-keygen -t ed25519 -f ~/.ssh/github_deploy -N "" -C "ragbot-server"
cat ~/.ssh/github_deploy.pub
```

GitHub → репозиторий → **Settings → Deploy keys → Add deploy key** (без write access).

```bash
cat >> ~/.ssh/config <<'CFG'
Host github.com
  IdentityFile ~/.ssh/github_deploy
CFG
git clone git@github.com:<USER>/ragbot.git ~/ragbot
```

## 5. Данные и .env

С ноутбука:

```bash
scp data/chunks_full.jsonl data/chunk_vecs_full.npy deploy@SERVER_IP:~/ragbot/data/
```

На сервере `~/ragbot/.env`:

```
OPENROUTER_API_KEY=sk-or-...
API_KEYS=<новый ключ для продакшена, не тот же, что локально>
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
APP_ENV=production
DOMAIN=1-2-3-4.sslip.io
```

`DOMAIN` — IP сервера через дефисы + `.sslip.io` (для 203.0.113.7 → `203-0-113-7.sslip.io`).

```bash
chmod 600 ~/ragbot/.env
```

## 6. Запуск

```bash
cd ~/ragbot
docker compose -f docker-compose.prod.yml run --rm --no-deps caddy caddy validate --config /etc/caddy/Caddyfile
docker compose -f docker-compose.prod.yml up -d --build
docker compose -f docker-compose.prod.yml ps
docker compose -f docker-compose.prod.yml logs -f caddy    # ждём "certificate obtained successfully"
```

Проверка с ноутбука:

```bash
curl https://1-2-3-4.sslip.io/health
curl -s https://1-2-3-4.sslip.io/v1/ask -H "X-API-Key: $PROD_KEY" -H "Content-Type: application/json" \
  -d '{"question": "How do I unpublish my site?"}'
curl -N https://1-2-3-4.sslip.io/v1/ask/stream -H "X-API-Key: $PROD_KEY" -H "Content-Type: application/json" \
  -d '{"question": "How do I unpublish my site?"}'
```

В Langfuse трейсы с тегом `production`.

## 7. Автодеплой (по желанию)

Ключ, которым GitHub Actions заходит на сервер:

```bash
# на ноутбуке
ssh-keygen -t ed25519 -f ~/.ssh/ragbot_actions -N "" -C "github-actions-deploy"
ssh-copy-id -i ~/.ssh/ragbot_actions.pub deploy@SERVER_IP
gh secret set DEPLOY_SSH_KEY < ~/.ssh/ragbot_actions
gh secret set DEPLOY_HOST --body "SERVER_IP"
gh secret set DEPLOY_USER --body "deploy"
gh secret set DEPLOY_DOMAIN --body "1-2-3-4.sslip.io"
```

После этого каждый push в `main` с зелёным CI сам выкатывается на сервер и проверяет `/health`.
Ручной запуск: `gh workflow run Deploy`.

## Если что-то пошло не так

| Симптом | Где смотреть |
|---|---|
| Caddy не получил сертификат | `logs caddy`; порты 80/443 открыты? DOMAIN совпадает с IP? Лимит Let's Encrypt на sslip.io — подождать или взять свой домен |
| `502` от Caddy | API не healthy: `logs api`, есть ли файлы в `data/` |
| Нет трейсов | в логе API `tracing enabled`? ключи Langfuse в `.env` |
| Откат | `git checkout <прошлый коммит> && docker compose -f docker-compose.prod.yml up -d --build` |
