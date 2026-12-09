' Kyotei bot launcher (hidden window, for Task Scheduler)
Set sh = CreateObject("WScript.Shell")
sh.Run "cmd /c cd /d C:\Users\murab\Desktop\kyotei_ai && set PYTHONIOENCODING=utf-8 && python auto_bot.py", 0, False
