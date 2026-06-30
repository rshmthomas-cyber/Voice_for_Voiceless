import requests

BOT_TOKEN = "8549686844:AAGaP3FAzkOZv1YfgXST-nZcDCpbnbtE3-g"
CHAT_ID = "1759721859D"

def send_telegram_alert(message):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    data = {
        "chat_id": CHAT_ID,
        "text": message
    }
    requests.post(url, data=data)

send_telegram_alert("🚨 Test Alert: Telegram bot is working!")
