using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Windows.Forms;

internal static class CT3DLauncher
{
    private const string SlicerExe = "Slicer.exe";
    private const string InstallPrefix = "3D Slicer ";

    [STAThread]
    private static int Main()
    {
        string moduleDirectory = Path.Combine(AppDomain.CurrentDomain.BaseDirectory,
            "apps", "slicer_module");
        if (!File.Exists(Path.Combine(moduleDirectory, "CT3DPlanner.py")))
        {
            return ShowError("Поместите CT3D.exe в корень репозитория ct3d.");
        }

        try
        {
            string executable = FindSlicer() ?? PickSlicer();
            if (executable == null)
            {
                return 0;
            }

            var startInfo = new ProcessStartInfo
            {
                FileName = executable,
                WorkingDirectory = Path.GetDirectoryName(executable),
                UseShellExecute = false,
                Arguments = "--additional-module-paths \"" + moduleDirectory + "\" "
                    + "--python-code \"slicer.util.selectModule('CT3DPlanner')\"",
            };
            using (Process.Start(startInfo))
            {
                return 0;
            }
        }
        catch (IOException error)
        {
            return ShowLaunchError(error);
        }
        catch (Win32Exception error)
        {
            return ShowLaunchError(error);
        }
        catch (UnauthorizedAccessException error)
        {
            return ShowLaunchError(error);
        }
    }

    private static string FindSlicer()
    {
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string programFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        string[] roots = { Path.Combine(local, "slicer.org"),
            Path.Combine(programFiles, "slicer.org"), programFiles };

        return roots.Where(Directory.Exists)
            .SelectMany(root => Directory.EnumerateDirectories(root, InstallPrefix + "*"))
            .OrderByDescending(InstalledVersion)
            .Select(folder => Path.Combine(folder, SlicerExe))
            .FirstOrDefault(File.Exists);
    }

    private static Version InstalledVersion(string directory)
    {
        string suffix = Path.GetFileName(directory).Substring(InstallPrefix.Length);
        Version version;
        return Version.TryParse(suffix, out version) ? version : new Version();
    }

    private static string PickSlicer()
    {
        using (var dialog = new OpenFileDialog())
        {
            dialog.Title = "Выберите Slicer.exe";
            dialog.Filter = "3D Slicer (Slicer.exe)|Slicer.exe";
            dialog.FileName = SlicerExe;
            dialog.CheckFileExists = true;
            if (dialog.ShowDialog() != DialogResult.OK)
            {
                return null;
            }
            if (!string.Equals(Path.GetFileName(dialog.FileName), SlicerExe,
                StringComparison.OrdinalIgnoreCase))
            {
                throw new IOException("Выберите файл Slicer.exe из каталога установки 3D Slicer.");
            }
            return dialog.FileName;
        }
    }

    private static int ShowLaunchError(Exception error)
    {
        return ShowError("Не удалось запустить 3D Slicer.\n\n" + error.Message);
    }

    private static int ShowError(string message)
    {
        MessageBox.Show(message, "CT3D Launcher", MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }
}
