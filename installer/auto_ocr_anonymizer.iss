; Inno Setup 6 script for Auto OCR Anonymizer (Zero-Download Offline Windows Installer)
; Build via: scripts\build_installer.ps1

#define MyAppName "Doc Anonymizer"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "Doc Anonymizer"
#define MyAppExeName "DocAnonymizer.exe"

[Setup]
AppId={{8E3C6B42-9A51-4F7D-8C2E-6E41A9F8D211}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
; Installs cleanly for non-technical users without requiring local admin rights:
DefaultDirName={autopf}\{#MyAppName}
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=..\dist\installer
OutputBaseFilename=DocAnonymizer-Setup-{#MyAppVersion}
SetupIconFile=..\assets\app_icon.ico
Compression=zip/6
SolidCompression=no
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "polish"; MessagesFile: "compiler:Languages\Polish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; Bundle the entire PyInstaller --onedir folder (runtime + Qt DLLs + offline EN/PL models)
Source: "..\dist\DocAnonymizer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
