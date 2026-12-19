@echo off
rem meshfix: можно перетащить STL/OBJ/PLY прямо на этот файл
python -m meshfix %*
if errorlevel 1 pause
