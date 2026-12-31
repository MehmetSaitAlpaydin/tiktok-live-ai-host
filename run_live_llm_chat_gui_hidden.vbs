Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
condaExe = shell.ExpandEnvironmentStrings("%USERPROFILE%") & "\miniconda3\Scripts\conda.exe"
If Not fso.FileExists(condaExe) Then condaExe = "conda"

command = "cmd /c cd /d """ & scriptDir & """ && """ & condaExe & """ run -n tiktoklive310 python """ & scriptDir & "\examples\live_llm_chat_gui.py"""
venvPython = scriptDir & "\.venv\Scripts\pythonw.exe"
If fso.FileExists(venvPython) Then
    shell.CurrentDirectory = scriptDir
    command = """" & venvPython & """ """ & scriptDir & "\examples\live_llm_chat_gui.py"""
End If
shell.Run command, 0, False
