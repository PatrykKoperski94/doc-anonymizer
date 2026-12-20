using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("Doc Anonymizer")]
[assembly: AssemblyDescription("Offline Document OCR & Anonymization Desktop Application")]
[assembly: AssemblyProduct("Doc Anonymizer")]
[assembly: AssemblyCompany("Doc Anonymizer")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

internal static class Launcher
{
    [STAThread]
    private static int Main(string[] args)
    {
        try
        {
            string appDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            string runtimeDir = Path.Combine(appDir, "runtime");
            string pythonw = Path.Combine(runtimeDir, "pythonw.exe");
            string sitePackages = Path.Combine(appDir, "site-packages");

            if (!File.Exists(pythonw))
            {
                MessageBox.Show(
                    "Brak wymaganych plików uruchomieniowych (runtime\\pythonw.exe).\n"
                    + "Zainstaluj ponownie aplikację Doc Anonymizer.",
                    "Doc Anonymizer",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            var psi = new ProcessStartInfo();
            psi.FileName = pythonw;
            psi.Arguments = "-s -m app.main";
            psi.WorkingDirectory = appDir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;

            // Strict isolation & 100% offline environment guarantees
            psi.EnvironmentVariables["PYTHONHOME"] = runtimeDir;
            psi.EnvironmentVariables["PYTHONPATH"] = appDir + ";" + sitePackages;
            psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["AUTO_ANONYMIZER_APP_ROOT"] = appDir;
            psi.EnvironmentVariables["HF_HUB_OFFLINE"] = "1";
            psi.EnvironmentVariables["TRANSFORMERS_OFFLINE"] = "1";
            psi.EnvironmentVariables["HF_DATASETS_OFFLINE"] = "1";
            psi.EnvironmentVariables["DO_NOT_TRACK"] = "1";
            psi.EnvironmentVariables["ANONYMIZED_TELEMETRY"] = "False";

            string pysideDir = Path.Combine(sitePackages, "PySide6");
            string shibokenDir = Path.Combine(sitePackages, "shiboken6");
            string existingPath = Environment.GetEnvironmentVariable("PATH") ?? "";
            psi.EnvironmentVariables["PATH"] =
                runtimeDir + ";"
                + Path.Combine(runtimeDir, "DLLs") + ";"
                + pysideDir + ";"
                + shibokenDir + ";"
                + existingPath;

            Process.Start(psi);
            return 0;
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                "Nie udało się uruchomić aplikacji Doc Anonymizer:\n\n" + ex.Message,
                "Doc Anonymizer",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return 1;
        }
    }
}
