"""Waiting, for every thread in here."""
import threading
import time


def nap(seconds):
    """time.sleep that always comes back. Python asks Windows for a timer every time it sleeps, and a PC that is out of memory refuses (WinError 1450, seen on a real one).
    The other way of waiting needs nothing new. It is only right to about 15 ms, so it is the spare one."""
    try:
        time.sleep(seconds)
    except OSError:
        threading.Event().wait(max(seconds, .001))
