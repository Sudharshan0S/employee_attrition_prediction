import threading
import webbrowser
import time
import os
import signal
import sys

from app.app import app

def run_flask():

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
def open_browser(url):

    browser_opened = False
    edge_paths = [
        "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe %s",
        "C:/Program Files/Microsoft/Edge/Application/msedge.exe %s"
    ]

    for path in edge_paths:

        try:

            webbrowser.get(path).open(url)

            browser_opened = True

            print("\nOpened In Microsoft Edge")

            break

        except:

            pass

    if not browser_opened:

        chrome_paths = [
            "C:/Program Files/Google/Chrome/Application/chrome.exe %s",
            "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe %s"
        ]

        for path in chrome_paths:

            try:

                webbrowser.get(path).open(url)

                browser_opened = True

                print("\nOpened In Google Chrome")

                break

            except:

                pass

    if not browser_opened:

        webbrowser.open(url)

        print("\nOpened In Default Browser")


def shutdown_handler(signal_received, frame):

    print("Shutting Down Application...")

    sys.exit(0)

signal.signal(
    signal.SIGINT,
    shutdown_handler
)

if __name__ == "__main__":
    print("EMPLOYEE ATTRITION AI PROJECT")

    print("\nStarting Flask Server...")

    flask_thread = threading.Thread(
        target=run_flask,
        daemon=True
    )

    flask_thread.start()


    # ====================================
    # Wait For Flask Startup
    # ====================================

    time.sleep(2)
    url = "http://127.0.0.1:5000"

    open_browser(url)

    print("Web Application Running Successfully!")

    print(f"\nApplication URL : {url}")

    print("\nPress CTRL + C To Stop Server")

    while True:

        time.sleep(1)