using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Threading;
using WinForms = System.Windows.Forms;

namespace WebcomicTranslatorLauncher
{
    static class Program
    {
        [STAThread]
        static void Main(string[] args)
        {
            ServicePointManager.SecurityProtocol = (SecurityProtocolType)3072 | (SecurityProtocolType)768;
            bool forceSetup = false;
            if (args != null)
            {
                foreach (string a in args)
                {
                    if (a == "--setup") forceSetup = true;
                }
            }
            Application app = new Application();
            app.ShutdownMode = ShutdownMode.OnMainWindowClose;
            MainWindow win = new MainWindow(forceSetup);
            app.Run(win);
        }
    }

    public class ModelOption
    {
        public string Key;
        public string Category;
        public string Title;
        public string Description;
        public string SizeHint;
        public bool DefaultSelected;
        public CheckBox Box;
        public Border Badge;
        public TextBlock BadgeText;

        public ModelOption(string key, string category, string title, string description, string sizeHint, bool defaultSelected)
        {
            Key = key;
            Category = category;
            Title = title;
            Description = description;
            SizeHint = sizeHint;
            DefaultSelected = defaultSelected;
        }
    }

    public class MainWindow : Window
    {
        private const string PayloadResourceName = "WebcomicTranslator.payload.zip";
        private const string PythonEmbedUrl = "https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip";
        private const string GetPipUrl = "https://bootstrap.pypa.io/get-pip.py";

        private static readonly string PortablePathBookmark = System.IO.Path.Combine(
            AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\'),
            ".webcomic_install_path"
        );
        private static readonly string FallbackPathBookmark = System.IO.Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "WebcomicTranslator",
            "install_path.txt"
        );

        // Navigation
        private Button _navSetup;
        private Button _navLauncher;
        private Grid _viewSetup;
        private Grid _viewLauncher;

        // Setup controls
        private TextBox _txtInstallDir;
        private Button _btnBrowse;
        private Button _btnScan;
        private TextBlock _lblDiskSpace;
        private Border _badgeWorkspace;
        private TextBlock _txtBadgeWorkspace;

        private CheckBox _chkExtractPayload;
        private TextBlock _txtExtractBadge;
        private CheckBox _chkPythonCore;
        private TextBlock _txtPythonBadge;
        private RadioButton _radCuda;
        private RadioButton _radCpu;
        private CheckBox _chkPkgTranslators;
        private CheckBox _chkPkgExtraOcr;
        private CheckBox _chkPkgPpocr;
        private CheckBox _chkPkgVlm;

        private StackPanel _pnlModelsList;
        private ScrollViewer _scrollModels;
        private Button _btnInstallStart;
        private Button _btnCancelSetup;
        private TextBlock _txtSetupStatus;
        private ProgressBar _progressSetup;
        private Button _btnToggleSetupLog;
        private Border _borderSetupLog;
        private RowDefinition _rowSetupLog;
        private TextBox _txtSetupLog;
        private bool _setupLogVisible = false;

        // Launcher controls
        private TextBlock _txtLaunchWorkspace;
        private TextBlock _txtLaunchPython;
        private Ellipse _dotApi;
        private TextBlock _txtApiStatus;
        private Ellipse _dotWeb;
        private TextBlock _txtWebStatus;
        private CheckBox _chkAutoOpenBrowser;
        private CheckBox _chkStartNgrok;
        private Button _btnStartStop;
        private Button _btnOpenWeb;
        private TextBox _txtServerLog;

        private readonly List<ModelOption> _modelOptions = new List<ModelOption>();
        private Process _procApi;
        private Process _procWeb;
        private Process _procNgrok;
        private CancellationTokenSource _setupCts;
        private Process _activeSetupProc;
        private WebClient _activeWebClient;
        private readonly object _setupLock = new object();
        private bool _isInstalling = false;
        private bool _isRunning = false;
        private bool _closing = false;

        public MainWindow(bool forceSetup)
        {
            InitializeModelOptions();
            ApplyThemeResources();
            BuildWindow();
            InitializeState(forceSetup);
        }

        private void InitializeModelOptions()
        {
            // Detection (all 4 Web UI options)
            _modelOptions.Add(new ModelOption("ogkalu_stable", "Detection", "Ogkalu Stable (YOLOv8m)", "Recommended default text & speech bubble detector (ogkalu_stable_dual)", "~100 MB", true));
            _modelOptions.Add(new ModelOption("ogkalu_rtdetr", "Detection", "Ogkalu RT-DETR v2 (ONNX)", "Fast ONNX text & bubble detector (ogkalu_rtdetr)", "~170 MB", false));
            _modelOptions.Add(new ModelOption("koharu_layout", "Detection", "Koharu Layout HighRes (RF-DETR 2XL)", "Highest accuracy for Japanese manga text, SFX & panels (koharu_layout)", "~1.3 GB", false));
            _modelOptions.Add(new ModelOption("ogkalu_combine", "Detection", "Ogkalu Combine (MIT CTD ONNX)", "ComicTextDetector ONNX engine (ogkalu_combine)", "~90 MB", false));

            // OCR (all Web UI options)
            _modelOptions.Add(new ModelOption("hayai_ocr", "OCR", "Hayai OCR v2.7", "Recommended fast JPN / CHN / KOR / ENG OCR (hayai_ocr)", "~400 MB", true));
            _modelOptions.Add(new ModelOption("baberu_ocr", "OCR", "Baberu OCR v1.2", "High-accuracy JPN / CHN / ENG OCR (baberu_ocr)", "~700 MB", false));
            _modelOptions.Add(new ModelOption("manga_ocr", "OCR", "Manga-OCR Base", "Dedicated Japanese manga OCR (manga-ocr)", "~440 MB", false));
            _modelOptions.Add(new ModelOption("manga_ocr_ar", "OCR", "Manga-OCR AR Experimental", "Alternative Japanese manga OCR (manga_ocr_ar)", "~450 MB", false));
            _modelOptions.Add(new ModelOption("pororo", "OCR", "Pororo OCR", "Fast Korean manhwa OCR (pororo)", "~200 MB", false));
            _modelOptions.Add(new ModelOption("ppocr_v5", "OCR", "PP-OCRv5 (ONNX + DBNet)", "Fast multilingual PP-OCRv5 & text line detector (ppocr_v5)", "~90 MB", true));
            _modelOptions.Add(new ModelOption("paddle_models", "OCR", "PaddleOCR v3/v4 Models", "Classic PaddleOCR & local_paddle auto-detect (paddle)", "~150 MB", false));
            _modelOptions.Add(new ModelOption("easyocr", "OCR", "EasyOCR (EN / JA / KO / ZH / Latin)", "EasyOCR Craft + multi-language weights & fallback (easyocr)", "~400 MB", true));
            _modelOptions.Add(new ModelOption("qwen3_vl", "OCR", "Qwen3-VL-2B (4-bit)", "Local VLM OCR for qwen3_vl / hybrid_qwen3_vl / local_qwen3_vl", "~2.2 GB", false));

            // Inpainting & Masks (all Web UI options; solid/none need no download)
            _modelOptions.Add(new ModelOption("lama_mit", "Inpainting & Masks", "MIT LaMa Default (lama)", "Default MIT inpainting.ckpt used by 'lama' engine", "~22 MB", true));
            _modelOptions.Add(new ModelOption("ogkalu_lama", "Inpainting & Masks", "Ogkalu Dynamic LaMa ONNX (ogkalu)", "Recommended fast ONNX LaMa text removal", "~200 MB", true));
            _modelOptions.Add(new ModelOption("aot", "Inpainting & Masks", "Ogkalu AOT Inpainting (aot)", "AOT-GAN ONNX manga inpainting weights", "~200 MB", false));
            _modelOptions.Add(new ModelOption("panelcleaner", "Inpainting & Masks", "PanelCleaner LaMa (panelcleaner)", "Big-LaMa PyTorch inpainting weights", "~200 MB", false));
            _modelOptions.Add(new ModelOption("sam", "Inpainting & Masks", "SAM ViT-B Bubble Mask (use_sam_masks)", "Pixel-accurate speech bubble segmentation masks", "~360 MB", false));

            // Upscaling, Font & Local Translation (Cloud/API translators need no download)
            _modelOptions.Add(new ModelOption("waifu2x", "Upscaling & Font", "Waifu2x 2x Page Upscaler (waifu2x)", "waifu2x-ncnn-vulkan binaries & anime/photo models", "~30 MB", false));
            _modelOptions.Add(new ModelOption("font_detection", "Upscaling & Font", "Yuzumarker Font Detector (yuzumarker)", "Auto font size & style analysis ONNX", "~100 MB", true));
            _modelOptions.Add(new ModelOption("nllb", "Local Translation", "NLLB-200 600M Offline Translator (nllb)", "Local offline translator (Gemini, Groq, DeepL, Baidu, Sarvam, Papago, Ollama need no download)", "~2.4 GB", false));
        }

        private void ApplyThemeResources()
        {
            string xaml =
                "<ResourceDictionary xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation' " +
                "xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'>" +
                "  <Style TargetType='Button'>" +
                "    <Setter Property='Foreground' Value='#F1F5F9'/>" +
                "    <Setter Property='Background' Value='#232A38'/>" +
                "    <Setter Property='BorderBrush' Value='#333D4F'/>" +
                "    <Setter Property='BorderThickness' Value='1'/>" +
                "    <Setter Property='Padding' Value='14,7'/>" +
                "    <Setter Property='FontSize' Value='13'/>" +
                "    <Setter Property='FontWeight' Value='SemiBold'/>" +
                "    <Setter Property='Cursor' Value='Hand'/>" +
                "    <Setter Property='Template'>" +
                "      <Setter.Value>" +
                "        <ControlTemplate TargetType='Button'>" +
                "          <Border x:Name='bd' Background='{TemplateBinding Background}' BorderBrush='{TemplateBinding BorderBrush}' BorderThickness='{TemplateBinding BorderThickness}' CornerRadius='6' Padding='{TemplateBinding Padding}'>" +
                "            <ContentPresenter HorizontalAlignment='Center' VerticalAlignment='Center' RecognizesAccessKey='False'/>" +
                "          </Border>" +
                "          <ControlTemplate.Triggers>" +
                "            <Trigger Property='IsMouseOver' Value='True'>" +
                "              <Setter TargetName='bd' Property='Opacity' Value='0.9'/>" +
                "            </Trigger>" +
                "            <Trigger Property='IsPressed' Value='True'>" +
                "              <Setter TargetName='bd' Property='Opacity' Value='0.78'/>" +
                "            </Trigger>" +
                "            <Trigger Property='IsEnabled' Value='False'>" +
                "              <Setter TargetName='bd' Property='Opacity' Value='0.45'/>" +
                "            </Trigger>" +
                "          </ControlTemplate.Triggers>" +
                "        </ControlTemplate>" +
                "      </Setter.Value>" +
                "    </Setter>" +
                "  </Style>" +
                "  <Style TargetType='TextBox'>" +
                "    <Setter Property='Background' Value='#0D1117'/>" +
                "    <Setter Property='Foreground' Value='#E2E8F0'/>" +
                "    <Setter Property='CaretBrush' Value='#60A5FA'/>" +
                "    <Setter Property='BorderBrush' Value='#2D3748'/>" +
                "    <Setter Property='BorderThickness' Value='1'/>" +
                "    <Setter Property='Padding' Value='10,7'/>" +
                "    <Setter Property='FontSize' Value='13'/>" +
                "    <Setter Property='VerticalContentAlignment' Value='Center'/>" +
                "    <Setter Property='Template'>" +
                "      <Setter.Value>" +
                "        <ControlTemplate TargetType='TextBox'>" +
                "          <Border Background='{TemplateBinding Background}' BorderBrush='{TemplateBinding BorderBrush}' BorderThickness='{TemplateBinding BorderThickness}' CornerRadius='6'>" +
                "            <ScrollViewer x:Name='PART_ContentHost' VerticalAlignment='{TemplateBinding VerticalContentAlignment}'/>" +
                "          </Border>" +
                "        </ControlTemplate>" +
                "      </Setter.Value>" +
                "    </Setter>" +
                "  </Style>" +
                "  <Style TargetType='CheckBox'>" +
                "    <Setter Property='Foreground' Value='#E2E8F0'/>" +
                "    <Setter Property='FontSize' Value='13'/>" +
                "    <Setter Property='Cursor' Value='Hand'/>" +
                "    <Setter Property='VerticalContentAlignment' Value='Center'/>" +
                "    <Setter Property='Template'>" +
                "      <Setter.Value>" +
                "        <ControlTemplate TargetType='CheckBox'>" +
                "          <StackPanel Orientation='Horizontal' Background='Transparent'>" +
                "            <Border x:Name='box' Width='17' Height='17' CornerRadius='4' Background='#0D1117' BorderBrush='#475569' BorderThickness='1.5' VerticalAlignment='Center' Margin='0,0,9,0'>" +
                "              <Path x:Name='chk' Data='M3,8 L7,12 L14,4' Stroke='White' StrokeThickness='2' StrokeStartLineCap='Round' StrokeEndLineCap='Round' Visibility='Collapsed'/>" +
                "            </Border>" +
                "            <ContentPresenter VerticalAlignment='Center' RecognizesAccessKey='False'/>" +
                "          </StackPanel>" +
                "          <ControlTemplate.Triggers>" +
                "            <Trigger Property='IsChecked' Value='True'>" +
                "              <Setter TargetName='box' Property='Background' Value='#2563EB'/>" +
                "              <Setter TargetName='box' Property='BorderBrush' Value='#3B82F6'/>" +
                "              <Setter TargetName='chk' Property='Visibility' Value='Visible'/>" +
                "            </Trigger>" +
                "            <Trigger Property='IsMouseOver' Value='True'>" +
                "              <Setter TargetName='box' Property='BorderBrush' Value='#60A5FA'/>" +
                "            </Trigger>" +
                "          </ControlTemplate.Triggers>" +
                "        </ControlTemplate>" +
                "      </Setter.Value>" +
                "    </Setter>" +
                "  </Style>" +
                "  <Style TargetType='RadioButton'>" +
                "    <Setter Property='Foreground' Value='#E2E8F0'/>" +
                "    <Setter Property='FontSize' Value='13'/>" +
                "    <Setter Property='Cursor' Value='Hand'/>" +
                "    <Setter Property='Template'>" +
                "      <Setter.Value>" +
                "        <ControlTemplate TargetType='RadioButton'>" +
                "          <StackPanel Orientation='Horizontal' Background='Transparent'>" +
                "            <Border x:Name='ring' Width='17' Height='17' CornerRadius='9' Background='#0D1117' BorderBrush='#475569' BorderThickness='1.5' VerticalAlignment='Center' Margin='0,0,9,0'>" +
                "              <Ellipse x:Name='dot' Width='7' Height='7' Fill='#3B82F6' Visibility='Collapsed'/>" +
                "            </Border>" +
                "            <ContentPresenter VerticalAlignment='Center' RecognizesAccessKey='False'/>" +
                "          </StackPanel>" +
                "          <ControlTemplate.Triggers>" +
                "            <Trigger Property='IsChecked' Value='True'>" +
                "              <Setter TargetName='ring' Property='BorderBrush' Value='#3B82F6'/>" +
                "              <Setter TargetName='dot' Property='Visibility' Value='Visible'/>" +
                "            </Trigger>" +
                "          </ControlTemplate.Triggers>" +
                "        </ControlTemplate>" +
                "      </Setter.Value>" +
                "    </Setter>" +
                "  </Style>" +
                "  <Style TargetType='ProgressBar'>" +
                "    <Setter Property='Height' Value='8'/>" +
                "    <Setter Property='Background' Value='#1E293B'/>" +
                "    <Setter Property='Foreground' Value='#22C55E'/>" +
                "    <Setter Property='Template'>" +
                "      <Setter.Value>" +
                "        <ControlTemplate TargetType='ProgressBar'>" +
                "          <Grid>" +
                "            <Border x:Name='PART_Track' Background='{TemplateBinding Background}' CornerRadius='4'/>" +
                "            <Border x:Name='PART_Indicator' HorizontalAlignment='Left' Background='{TemplateBinding Foreground}' CornerRadius='4'/>" +
                "          </Grid>" +
                "        </ControlTemplate>" +
                "      </Setter.Value>" +
                "    </Setter>" +
                "  </Style>" +
                "</ResourceDictionary>";

            ResourceDictionary dict = (ResourceDictionary)XamlReader.Parse(xaml);
            Resources.MergedDictionaries.Add(dict);
        }

        private void BuildWindow()
        {
            Title = "Webcomic Translator";
            Width = 1040;
            Height = 780;
            MinWidth = 900;
            MinHeight = 660;
            WindowStartupLocation = WindowStartupLocation.CenterScreen;
            Background = BrushHex("#0B0E14");
            Foreground = BrushHex("#F1F5F9");
            FontFamily = new FontFamily("Segoe UI");

            Grid root = new Grid();
            root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(64) });
            root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

            // Header bar
            Border header = new Border();
            header.Background = BrushHex("#111622");
            header.BorderBrush = BrushHex("#1F2937");
            header.BorderThickness = new Thickness(0, 0, 0, 1);
            header.Padding = new Thickness(20, 0, 20, 0);

            Grid headerGrid = new Grid();
            headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel titleStack = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
            titleStack.Children.Add(new TextBlock
            {
                Text = "Webcomic Translator",
                FontSize = 18,
                FontWeight = FontWeights.Bold,
                Foreground = BrushHex("#F8FAFC")
            });
            titleStack.Children.Add(new TextBlock
            {
                Text = "Portable Manga & Webcomic AI Translation Suite",
                FontSize = 12,
                Foreground = BrushHex("#94A3B8"),
                Margin = new Thickness(0, 1, 0, 0)
            });
            Grid.SetColumn(titleStack, 0);
            headerGrid.Children.Add(titleStack);

            Border navPill = new Border();
            navPill.Background = BrushHex("#0B0E14");
            navPill.BorderBrush = BrushHex("#242C3D");
            navPill.BorderThickness = new Thickness(1);
            navPill.CornerRadius = new CornerRadius(8);
            navPill.Padding = new Thickness(4);
            navPill.VerticalAlignment = VerticalAlignment.Center;

            StackPanel navStack = new StackPanel { Orientation = Orientation.Horizontal };
            _navSetup = new Button { Content = "Setup & Downloads", BorderThickness = new Thickness(0), Padding = new Thickness(16, 6, 16, 6) };
            _navLauncher = new Button { Content = "App Launcher", BorderThickness = new Thickness(0), Padding = new Thickness(16, 6, 16, 6), Margin = new Thickness(4, 0, 0, 0) };
            _navSetup.Click += delegate { SwitchView(true); };
            _navLauncher.Click += delegate { SwitchView(false); };
            navStack.Children.Add(_navSetup);
            navStack.Children.Add(_navLauncher);
            navPill.Child = navStack;
            Grid.SetColumn(navPill, 1);
            headerGrid.Children.Add(navPill);

            header.Child = headerGrid;
            Grid.SetRow(header, 0);
            root.Children.Add(header);

            // Body container
            Grid body = new Grid { Margin = new Thickness(18, 16, 18, 16) };
            _viewSetup = BuildSetupView();
            _viewLauncher = BuildLauncherView();
            body.Children.Add(_viewSetup);
            body.Children.Add(_viewLauncher);
            Grid.SetRow(body, 1);
            root.Children.Add(body);

            Content = root;
            Closing += OnWindowClosing;
        }

        private Grid BuildSetupView()
        {
            Grid grid = new Grid();
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Folder card
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Runtime card
            grid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Models card
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Action bar
            _rowSetupLog = new RowDefinition { Height = new GridLength(0) };       // Expandable log drawer
            grid.RowDefinitions.Add(_rowSetupLog);

            // 1. Folder card
            Border cardDir = CreateCard();
            cardDir.Margin = new Thickness(0, 0, 0, 12);
            StackPanel spDir = new StackPanel();

            Grid dirHeader = new Grid { Margin = new Thickness(0, 0, 0, 8) };
            dirHeader.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            dirHeader.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            dirHeader.Children.Add(CreateSectionTitle("1. Installation Folder"));

            _badgeWorkspace = CreatePillBadge("Checking...", "#1E293B", "#94A3B8", out _txtBadgeWorkspace);
            Grid.SetColumn(_badgeWorkspace, 1);
            dirHeader.Children.Add(_badgeWorkspace);
            spDir.Children.Add(dirHeader);

            Grid dirInputRow = new Grid();
            dirInputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            dirInputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            dirInputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            _txtInstallDir = new TextBox { VerticalContentAlignment = VerticalAlignment.Center };
            _txtInstallDir.TextChanged += delegate { UpdateDiskSpaceLabel(); };
            Grid.SetColumn(_txtInstallDir, 0);

            _btnBrowse = new Button { Content = "Browse...", Margin = new Thickness(8, 0, 0, 0), MinWidth = 96 };
            _btnBrowse.Click += OnBrowseClick;
            Grid.SetColumn(_btnBrowse, 1);

            _btnScan = new Button { Content = "Scan Status", Margin = new Thickness(8, 0, 0, 0), MinWidth = 104 };
            _btnScan.Click += delegate { RefreshInstalledIndicators(); };
            Grid.SetColumn(_btnScan, 2);

            dirInputRow.Children.Add(_txtInstallDir);
            dirInputRow.Children.Add(_btnBrowse);
            dirInputRow.Children.Add(_btnScan);
            spDir.Children.Add(dirInputRow);

            _lblDiskSpace = new TextBlock
            {
                Text = "Checking drive space...",
                FontSize = 12,
                Foreground = BrushHex("#94A3B8"),
                Margin = new Thickness(0, 6, 0, 0)
            };
            spDir.Children.Add(_lblDiskSpace);
            cardDir.Child = spDir;
            Grid.SetRow(cardDir, 0);
            grid.Children.Add(cardDir);

            // 2. Runtime & Python packages card
            Border cardPkg = CreateCard();
            cardPkg.Margin = new Thickness(0, 0, 0, 12);
            StackPanel spPkg = new StackPanel();
            spPkg.Children.Add(CreateSectionTitle("2. Runtime & Python Packages"));

            Grid pkgCols = new Grid { Margin = new Thickness(0, 8, 0, 0) };
            pkgCols.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            pkgCols.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(20) });
            pkgCols.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.15, GridUnitType.Star) });

            StackPanel leftCol = new StackPanel();
            _chkExtractPayload = new CheckBox { IsChecked = true, Margin = new Thickness(0, 2, 0, 8) };
            _chkExtractPayload.Content = CreateLabelWithBadge("Extract / sync bundled code & fonts", "Required", "#1E3A8A", "#93C5FD", out _txtExtractBadge);
            leftCol.Children.Add(_chkExtractPayload);

            _chkPythonCore = new CheckBox { IsChecked = true, Margin = new Thickness(0, 0, 0, 10) };
            _chkPythonCore.Content = CreateLabelWithBadge("Portable Python 3.10.11 + Core Web UI", "Required", "#1E3A8A", "#93C5FD", out _txtPythonBadge);
            leftCol.Children.Add(_chkPythonCore);

            _radCuda = new RadioButton
            {
                Content = "NVIDIA GPU (PyTorch CUDA 12.6 — Recommended)",
                IsChecked = true,
                GroupName = "ComputeMode",
                Margin = new Thickness(0, 0, 0, 6)
            };
            _radCpu = new RadioButton
            {
                Content = "CPU Only (No NVIDIA GPU — slower)",
                GroupName = "ComputeMode"
            };
            leftCol.Children.Add(_radCuda);
            leftCol.Children.Add(_radCpu);
            Grid.SetColumn(leftCol, 0);
            pkgCols.Children.Add(leftCol);

            StackPanel rightCol = new StackPanel();
            _chkPkgTranslators = new CheckBox { Content = "Translators & APIs (Groq, Gemini, DeepL, NLLB)", IsChecked = true, Margin = new Thickness(0, 2, 0, 8) };
            _chkPkgExtraOcr = new CheckBox { Content = "Extra OCR Stack (Manga-OCR, EasyOCR, Pororo, ONNX)", IsChecked = true, Margin = new Thickness(0, 0, 0, 8) };
            _chkPkgPpocr = new CheckBox { Content = "PP-OCRv5 & PaddleOCR GPU (RapidOCR + CUDA 11.8)", IsChecked = true, Margin = new Thickness(0, 0, 0, 8) };
            _chkPkgVlm = new CheckBox { Content = "VLM OCR Stack (Transformers + bitsandbytes)", IsChecked = true };
            rightCol.Children.Add(_chkPkgTranslators);
            rightCol.Children.Add(_chkPkgExtraOcr);
            rightCol.Children.Add(_chkPkgPpocr);
            rightCol.Children.Add(_chkPkgVlm);
            Grid.SetColumn(rightCol, 2);
            pkgCols.Children.Add(rightCol);

            spPkg.Children.Add(pkgCols);
            cardPkg.Child = spPkg;
            Grid.SetRow(cardPkg, 1);
            grid.Children.Add(cardPkg);

            // 3. AI Models checklist card
            Border cardModels = CreateCard();
            cardModels.Margin = new Thickness(0, 0, 0, 12);
            Grid modelsGrid = new Grid();
            modelsGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            modelsGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

            Grid modelHeader = new Grid { Margin = new Thickness(0, 0, 0, 10) };
            modelHeader.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            modelHeader.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel modelTitleBox = new StackPanel();
            modelTitleBox.Children.Add(CreateSectionTitle("3. Select AI Models to Download"));
            modelTitleBox.Children.Add(new TextBlock
            {
                Text = "Covers every Web UI Detection, OCR, Inpainting, Upscaler, Font & Local Translator model. (Solid/None & API translators need no download.)",
                FontSize = 12,
                Foreground = BrushHex("#94A3B8"),
                Margin = new Thickness(0, 2, 0, 0)
            });
            Grid.SetColumn(modelTitleBox, 0);
            modelHeader.Children.Add(modelTitleBox);

            StackPanel presetBar = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            Button btnRec = new Button { Content = "Recommended", Background = BrushHex("#1D4ED8"), BorderBrush = BrushHex("#2563EB"), Padding = new Thickness(12, 5, 12, 5), FontSize = 12 };
            Button btnAll = new Button { Content = "Select All", Margin = new Thickness(6, 0, 0, 0), Padding = new Thickness(12, 5, 12, 5), FontSize = 12 };
            Button btnNone = new Button { Content = "Select None", Margin = new Thickness(6, 0, 0, 0), Padding = new Thickness(12, 5, 12, 5), FontSize = 12 };
            btnRec.Click += delegate { ApplyModelPreset("recommended"); };
            btnAll.Click += delegate { ApplyModelPreset("all"); };
            btnNone.Click += delegate { ApplyModelPreset("none"); };
            presetBar.Children.Add(btnRec);
            presetBar.Children.Add(btnAll);
            presetBar.Children.Add(btnNone);
            Grid.SetColumn(presetBar, 1);
            modelHeader.Children.Add(presetBar);

            Grid.SetRow(modelHeader, 0);
            modelsGrid.Children.Add(modelHeader);

            _scrollModels = new ScrollViewer
            {
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
                Padding = new Thickness(0, 0, 6, 0)
            };
            _pnlModelsList = new StackPanel();
            PopulateModelRows();
            _scrollModels.Content = _pnlModelsList;
            Grid.SetRow(_scrollModels, 1);
            modelsGrid.Children.Add(_scrollModels);

            cardModels.Child = modelsGrid;
            Grid.SetRow(cardModels, 2);
            grid.Children.Add(cardModels);

            // 4. Action + Progress bar
            Border actionBar = CreateCard();
            actionBar.Padding = new Thickness(14, 12, 14, 12);
            Grid actGrid = new Grid();
            actGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            actGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            actGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel actBtns = new StackPanel { Orientation = Orientation.Horizontal };
            _btnInstallStart = new Button
            {
                Content = "Download Selected & Start App",
                Background = BrushHex("#16A34A"),
                BorderBrush = BrushHex("#22C55E"),
                Padding = new Thickness(20, 10, 20, 10),
                FontSize = 13.5,
                FontWeight = FontWeights.Bold
            };
            _btnInstallStart.Click += OnInstallAndStartClick;

            _btnCancelSetup = new Button
            {
                Content = "Cancel",
                Background = BrushHex("#DC2626"),
                BorderBrush = BrushHex("#EF4444"),
                Padding = new Thickness(16, 10, 16, 10),
                Margin = new Thickness(8, 0, 0, 0),
                FontSize = 13.5,
                FontWeight = FontWeights.Bold,
                Visibility = Visibility.Collapsed
            };
            _btnCancelSetup.Click += OnCancelSetupClick;

            actBtns.Children.Add(_btnInstallStart);
            actBtns.Children.Add(_btnCancelSetup);
            Grid.SetColumn(actBtns, 0);
            actGrid.Children.Add(actBtns);

            StackPanel progStack = new StackPanel { VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(16, 0, 16, 0) };
            _txtSetupStatus = new TextBlock
            {
                Text = "Ready. Choose components above and click 'Download Selected & Start App'.",
                FontSize = 12.5,
                Foreground = BrushHex("#CBD5E1"),
                TextTrimming = TextTrimming.CharacterEllipsis,
                Margin = new Thickness(0, 0, 0, 6)
            };
            _progressSetup = new ProgressBar { Minimum = 0, Maximum = 100, Value = 0 };
            progStack.Children.Add(_txtSetupStatus);
            progStack.Children.Add(_progressSetup);
            Grid.SetColumn(progStack, 1);
            actGrid.Children.Add(progStack);

            _btnToggleSetupLog = new Button { Content = "Show Log", Padding = new Thickness(12, 8, 12, 8), FontSize = 12 };
            _btnToggleSetupLog.Click += delegate { ToggleSetupLog(!_setupLogVisible); };
            Grid.SetColumn(_btnToggleSetupLog, 2);
            actGrid.Children.Add(_btnToggleSetupLog);

            actionBar.Child = actGrid;
            Grid.SetRow(actionBar, 3);
            grid.Children.Add(actionBar);

            // 5. Collapsible Setup Log Drawer
            _borderSetupLog = new Border
            {
                Background = BrushHex("#090C10"),
                BorderBrush = BrushHex("#1F2937"),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(8),
                Margin = new Thickness(0, 10, 0, 0),
                Padding = new Thickness(6),
                Visibility = Visibility.Collapsed
            };
            _txtSetupLog = CreateLogBox();
            _borderSetupLog.Child = _txtSetupLog;
            Grid.SetRow(_borderSetupLog, 4);
            grid.Children.Add(_borderSetupLog);

            return grid;
        }

        private void PopulateModelRows()
        {
            string currentCat = null;
            foreach (ModelOption opt in _modelOptions)
            {
                if (opt.Category != currentCat)
                {
                    currentCat = opt.Category;
                    _pnlModelsList.Children.Add(new TextBlock
                    {
                        Text = currentCat.ToUpperInvariant(),
                        FontSize = 11,
                        FontWeight = FontWeights.Bold,
                        Foreground = BrushHex("#60A5FA"),
                        Margin = new Thickness(4, _pnlModelsList.Children.Count == 0 ? 0 : 10, 0, 6)
                    });
                }

                Border rowBorder = new Border
                {
                    Background = BrushHex("#0F141E"),
                    BorderBrush = BrushHex("#1E2634"),
                    BorderThickness = new Thickness(1),
                    CornerRadius = new CornerRadius(6),
                    Padding = new Thickness(10, 7, 10, 7),
                    Margin = new Thickness(0, 0, 0, 5)
                };

                Grid rowGrid = new Grid();
                rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
                rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
                rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

                CheckBox cb = new CheckBox { IsChecked = opt.DefaultSelected };
                StackPanel textStack = new StackPanel { Orientation = Orientation.Horizontal };
                textStack.Children.Add(new TextBlock
                {
                    Text = opt.Title,
                    FontWeight = FontWeights.SemiBold,
                    Foreground = BrushHex("#F1F5F9")
                });
                textStack.Children.Add(new TextBlock
                {
                    Text = "  —  " + opt.Description,
                    Foreground = BrushHex("#94A3B8"),
                    FontSize = 12.5,
                    VerticalAlignment = VerticalAlignment.Center
                });
                cb.Content = textStack;
                opt.Box = cb;
                Grid.SetColumn(cb, 0);
                rowGrid.Children.Add(cb);

                TextBlock txtSize = new TextBlock
                {
                    Text = opt.SizeHint,
                    Foreground = BrushHex("#64748B"),
                    FontSize = 12,
                    VerticalAlignment = VerticalAlignment.Center,
                    Margin = new Thickness(10, 0, 10, 0)
                };
                Grid.SetColumn(txtSize, 1);
                rowGrid.Children.Add(txtSize);

                TextBlock badgeTxt;
                Border badge = CreatePillBadge("Download", "#1E293B", "#94A3B8", out badgeTxt);
                opt.Badge = badge;
                opt.BadgeText = badgeTxt;
                Grid.SetColumn(badge, 2);
                rowGrid.Children.Add(badge);

                rowBorder.Child = rowGrid;
                _pnlModelsList.Children.Add(rowBorder);
            }
        }

        private Grid BuildLauncherView()
        {
            Grid grid = new Grid();
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            grid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

            // Status card
            Border cardStatus = CreateCard();
            cardStatus.Margin = new Thickness(0, 0, 0, 12);
            StackPanel spStatus = new StackPanel();
            spStatus.Children.Add(CreateSectionTitle("Environment & Servers"));

            Grid infoGrid = new Grid { Margin = new Thickness(0, 8, 0, 10) };
            infoGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            infoGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            _txtLaunchWorkspace = new TextBlock { FontSize = 12.5, Foreground = BrushHex("#94A3B8"), TextTrimming = TextTrimming.CharacterEllipsis };
            _txtLaunchPython = new TextBlock { FontSize = 12.5, Foreground = BrushHex("#94A3B8"), TextTrimming = TextTrimming.CharacterEllipsis };
            Grid.SetColumn(_txtLaunchWorkspace, 0);
            Grid.SetColumn(_txtLaunchPython, 1);
            infoGrid.Children.Add(_txtLaunchWorkspace);
            infoGrid.Children.Add(_txtLaunchPython);
            spStatus.Children.Add(infoGrid);

            StackPanel chipsRow = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 12) };
            chipsRow.Children.Add(CreateServiceChip("Detection API (:8000): Stopped", out _dotApi, out _txtApiStatus));
            Border webChip = CreateServiceChip("Web UI (:5000): Stopped", out _dotWeb, out _txtWebStatus);
            webChip.Margin = new Thickness(12, 0, 0, 0);
            chipsRow.Children.Add(webChip);
            spStatus.Children.Add(chipsRow);

            StackPanel optsRow = new StackPanel { Orientation = Orientation.Horizontal };
            _chkAutoOpenBrowser = new CheckBox { Content = "Auto-open http://localhost:5000 when ready", IsChecked = true };
            _chkStartNgrok = new CheckBox { Content = "Start ngrok tunnel (requires Node.js/npx)", IsChecked = false, Margin = new Thickness(24, 0, 0, 0) };
            optsRow.Children.Add(_chkAutoOpenBrowser);
            optsRow.Children.Add(_chkStartNgrok);
            spStatus.Children.Add(optsRow);

            cardStatus.Child = spStatus;
            Grid.SetRow(cardStatus, 0);
            grid.Children.Add(cardStatus);

            // Action buttons row
            WrapPanel btnBar = new WrapPanel { Margin = new Thickness(0, 0, 0, 12) };
            _btnStartStop = new Button
            {
                Content = "Start Web App",
                Background = BrushHex("#16A34A"),
                BorderBrush = BrushHex("#22C55E"),
                Padding = new Thickness(20, 9, 20, 9),
                FontWeight = FontWeights.Bold,
                Margin = new Thickness(0, 0, 8, 6)
            };
            _btnStartStop.Click += OnStartStopClick;

            _btnOpenWeb = new Button
            {
                Content = "Open Browser UI",
                Background = BrushHex("#1D4ED8"),
                BorderBrush = BrushHex("#2563EB"),
                Margin = new Thickness(0, 0, 8, 6)
            };
            _btnOpenWeb.Click += delegate { OpenBrowser("http://localhost:5000"); };

            Button btnBatch = new Button { Content = "Run Batch CLI", Margin = new Thickness(0, 0, 8, 6) };
            btnBatch.Click += OnRunBatchClick;

            Button btnIn = new Button { Content = "Input Folder", Margin = new Thickness(0, 0, 8, 6) };
            btnIn.Click += delegate { OpenSubFolder("input"); };

            Button btnOut = new Button { Content = "Output Folder", Margin = new Thickness(0, 0, 8, 6) };
            btnOut.Click += delegate { OpenSubFolder("output"); };

            Button btnManage = new Button
            {
                Content = "Manage Downloads & Setup",
                Background = BrushHex("#4C1D95"),
                BorderBrush = BrushHex("#6D28D9"),
                Margin = new Thickness(0, 0, 0, 6)
            };
            btnManage.Click += delegate
            {
                SwitchView(true);
                RefreshInstalledIndicators();
            };

            btnBar.Children.Add(_btnStartStop);
            btnBar.Children.Add(_btnOpenWeb);
            btnBar.Children.Add(btnBatch);
            btnBar.Children.Add(btnIn);
            btnBar.Children.Add(btnOut);
            btnBar.Children.Add(btnManage);
            Grid.SetRow(btnBar, 1);
            grid.Children.Add(btnBar);

            // Server Log Card
            Border logCard = CreateCard();
            logCard.Padding = new Thickness(10);
            Grid logGrid = new Grid();
            logGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            logGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

            Grid logHdr = new Grid { Margin = new Thickness(4, 0, 4, 8) };
            logHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            logHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            logHdr.Children.Add(CreateSectionTitle("Live Server Logs"));
            Button btnClearLog = new Button { Content = "Clear", Padding = new Thickness(10, 4, 10, 4), FontSize = 12 };
            btnClearLog.Click += delegate { _txtServerLog.Clear(); };
            Grid.SetColumn(btnClearLog, 1);
            logHdr.Children.Add(btnClearLog);
            Grid.SetRow(logHdr, 0);
            logGrid.Children.Add(logHdr);

            _txtServerLog = CreateLogBox();
            Grid.SetRow(_txtServerLog, 1);
            logGrid.Children.Add(_txtServerLog);

            logCard.Child = logGrid;
            Grid.SetRow(logCard, 2);
            grid.Children.Add(logCard);

            return grid;
        }

        private Border CreateCard()
        {
            return new Border
            {
                Background = BrushHex("#151B26"),
                BorderBrush = BrushHex("#242D3D"),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(10),
                Padding = new Thickness(16, 13, 16, 13)
            };
        }

        private TextBlock CreateSectionTitle(string text)
        {
            return new TextBlock
            {
                Text = text,
                FontSize = 14,
                FontWeight = FontWeights.Bold,
                Foreground = BrushHex("#F8FAFC"),
                VerticalAlignment = VerticalAlignment.Center
            };
        }

        private Border CreatePillBadge(string text, string bgHex, string fgHex, out TextBlock txtOut)
        {
            txtOut = new TextBlock
            {
                Text = text,
                FontSize = 11,
                FontWeight = FontWeights.SemiBold,
                Foreground = BrushHex(fgHex)
            };
            return new Border
            {
                Background = BrushHex(bgHex),
                CornerRadius = new CornerRadius(10),
                Padding = new Thickness(9, 3, 9, 3),
                VerticalAlignment = VerticalAlignment.Center,
                Child = txtOut
            };
        }

        private StackPanel CreateLabelWithBadge(string labelText, string badgeText, string bgHex, string fgHex, out TextBlock badgeTextOut)
        {
            StackPanel sp = new StackPanel { Orientation = Orientation.Horizontal };
            sp.Children.Add(new TextBlock { Text = labelText, VerticalAlignment = VerticalAlignment.Center });
            Border b = CreatePillBadge(badgeText, bgHex, fgHex, out badgeTextOut);
            b.Margin = new Thickness(8, 0, 0, 0);
            sp.Children.Add(b);
            return sp;
        }

        private Border CreateServiceChip(string initialText, out Ellipse dotOut, out TextBlock txtOut)
        {
            dotOut = new Ellipse { Width = 9, Height = 9, Fill = BrushHex("#64748B"), VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 8, 0) };
            txtOut = new TextBlock { Text = initialText, FontSize = 12.5, FontWeight = FontWeights.SemiBold, Foreground = BrushHex("#CBD5E1"), VerticalAlignment = VerticalAlignment.Center };
            StackPanel sp = new StackPanel { Orientation = Orientation.Horizontal };
            sp.Children.Add(dotOut);
            sp.Children.Add(txtOut);
            return new Border
            {
                Background = BrushHex("#0F141E"),
                BorderBrush = BrushHex("#242D3D"),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(8),
                Padding = new Thickness(12, 7, 14, 7),
                Child = sp
            };
        }

        private TextBox CreateLogBox()
        {
            return new TextBox
            {
                IsReadOnly = true,
                AcceptsReturn = true,
                TextWrapping = TextWrapping.Wrap,
                VerticalContentAlignment = VerticalAlignment.Stretch,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
                FontFamily = new FontFamily("Consolas"),
                FontSize = 12,
                Background = BrushHex("#090C10"),
                Foreground = BrushHex("#D8DEE9"),
                BorderBrush = BrushHex("#1F2937"),
                Padding = new Thickness(10)
            };
        }

        private static SolidColorBrush BrushHex(string hex)
        {
            SolidColorBrush b = (SolidColorBrush)new BrushConverter().ConvertFromString(hex);
            b.Freeze();
            return b;
        }

        private void SwitchView(bool showSetup)
        {
            _viewSetup.Visibility = showSetup ? Visibility.Visible : Visibility.Collapsed;
            _viewLauncher.Visibility = showSetup ? Visibility.Collapsed : Visibility.Visible;

            _navSetup.Background = BrushHex(showSetup ? "#2563EB" : "Transparent");
            _navSetup.Foreground = BrushHex(showSetup ? "#FFFFFF" : "#94A3B8");
            _navLauncher.Background = BrushHex(!showSetup ? "#2563EB" : "Transparent");
            _navLauncher.Foreground = BrushHex(!showSetup ? "#FFFFFF" : "#94A3B8");
        }

        private void ToggleSetupLog(bool show)
        {
            _setupLogVisible = show;
            _borderSetupLog.Visibility = show ? Visibility.Visible : Visibility.Collapsed;
            _rowSetupLog.Height = show ? new GridLength(165) : new GridLength(0);
            _btnToggleSetupLog.Content = show ? "Hide Log" : "Show Log";
        }

        private void ApplyModelPreset(string preset)
        {
            foreach (ModelOption opt in _modelOptions)
            {
                if (preset == "all") opt.Box.IsChecked = true;
                else if (preset == "none") opt.Box.IsChecked = false;
                else opt.Box.IsChecked = opt.DefaultSelected;
            }
        }

        private void InitializeState(bool forceSetup)
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
            string defaultDir = exeDir;

            if (!IsProjectDir(exeDir))
            {
                string saved = LoadSavedInstallPath();
                defaultDir = !string.IsNullOrEmpty(saved)
                    ? saved
                    : System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "WebcomicTranslator");
            }

            _txtInstallDir.Text = defaultDir;
            UpdateDiskSpaceLabel();
            RefreshInstalledIndicators();

            string py = ResolvePython(defaultDir);
            if (!forceSetup && IsProjectDir(defaultDir) && !string.IsNullOrEmpty(py))
            {
                SwitchView(false);
                AppendServerLog("[LAUNCHER] Existing installation ready. Click 'Start Web App' or 'Manage Downloads & Setup'.");
            }
            else
            {
                SwitchView(true);
                AppendSetupLog("[SETUP] Welcome! Choose your folder, runtime options, and models to download.");
            }
        }

        private bool IsProjectDir(string dir)
        {
            if (string.IsNullOrEmpty(dir)) return false;
            return File.Exists(System.IO.Path.Combine(dir, "web", "app.py"))
                && File.Exists(System.IO.Path.Combine(dir, "core", "batch_processor.py"));
        }

        private string LoadSavedInstallPath()
        {
            string[] candidates = new string[] { PortablePathBookmark, FallbackPathBookmark };
            foreach (string file in candidates)
            {
                try
                {
                    if (File.Exists(file))
                    {
                        string p = File.ReadAllText(file, Encoding.UTF8).Trim();
                        if (!string.IsNullOrEmpty(p)) return p;
                    }
                }
                catch { }
            }
            return null;
        }

        private void SaveInstallPath(string dir)
        {
            // Keep bookmark next to the .exe so C: AppData is never touched when portable
            try
            {
                File.WriteAllText(PortablePathBookmark, dir, Encoding.UTF8);
                return;
            }
            catch { }

            try
            {
                Directory.CreateDirectory(System.IO.Path.GetDirectoryName(FallbackPathBookmark));
                File.WriteAllText(FallbackPathBookmark, dir, Encoding.UTF8);
            }
            catch { }
        }

        private string ResolvePython(string appDir)
        {
            if (string.IsNullOrEmpty(appDir) || !Directory.Exists(appDir)) return null;

            string[] pathFiles = new string[] {
                System.IO.Path.Combine(appDir, "runtime", ".python_path.txt"),
                System.IO.Path.Combine(appDir, ".python_path.txt")
            };
            foreach (string pf in pathFiles)
            {
                if (File.Exists(pf))
                {
                    try
                    {
                        string raw = File.ReadAllText(pf).Trim();
                        if (!string.IsNullOrEmpty(raw))
                        {
                            string candidate = System.IO.Path.IsPathRooted(raw)
                                ? raw
                                : System.IO.Path.GetFullPath(System.IO.Path.Combine(appDir, raw));
                            if (File.Exists(candidate)) return candidate;
                        }
                    }
                    catch { }
                }
            }

            string[] localBins = new string[] {
                System.IO.Path.Combine(appDir, "runtime", "python", "python.exe"),
                System.IO.Path.Combine(appDir, "python", "python.exe"),
                System.IO.Path.Combine(appDir, "venv", "Scripts", "python.exe")
            };
            foreach (string bin in localBins)
            {
                if (File.Exists(bin)) return bin;
            }
            return null;
        }

        private void UpdateDiskSpaceLabel()
        {
            try
            {
                string dir = _txtInstallDir.Text.Trim();
                if (string.IsNullOrEmpty(dir)) return;
                string root = System.IO.Path.GetPathRoot(System.IO.Path.GetFullPath(dir));
                DriveInfo di = new DriveInfo(root);
                double freeGb = di.AvailableFreeSpace / (1024.0 * 1024.0 * 1024.0);
                _lblDiskSpace.Text = string.Format("Drive {0} Free Space: {1:F1} GB", root, freeGb);
            }
            catch
            {
                _lblDiskSpace.Text = "Disk space info unavailable for path.";
            }
        }

        private void RefreshInstalledIndicators()
        {
            string appDir = _txtInstallDir.Text.Trim();
            string py = ResolvePython(appDir);
            bool hasProject = IsProjectDir(appDir);

            _txtBadgeWorkspace.Text = (hasProject && !string.IsNullOrEmpty(py)) ? "Installed" : "Needs Setup";
            _badgeWorkspace.Background = BrushHex((hasProject && !string.IsNullOrEmpty(py)) ? "#14532D" : "#1E293B");
            _txtBadgeWorkspace.Foreground = BrushHex((hasProject && !string.IsNullOrEmpty(py)) ? "#86EFAC" : "#94A3B8");

            _txtExtractBadge.Text = hasProject ? "Present" : "Required";
            _chkExtractPayload.IsChecked = !hasProject;
            _txtPythonBadge.Text = !string.IsNullOrEmpty(py) ? "Ready" : "Will Download";

            _txtLaunchWorkspace.Text = "Workspace: " + appDir;
            _txtLaunchPython.Text = "Python: " + (py ?? "Not installed yet");

            if (string.IsNullOrEmpty(py) || !File.Exists(System.IO.Path.Combine(appDir, "scripts", "download_selected_models.py")))
            {
                foreach (ModelOption opt in _modelOptions)
                {
                    opt.Badge.Background = BrushHex("#1E293B");
                    opt.BadgeText.Foreground = BrushHex("#94A3B8");
                    opt.BadgeText.Text = "Download";
                }
                return;
            }

            Task.Run(delegate
            {
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo();
                    psi.FileName = py;
                    psi.Arguments = "\"scripts\\download_selected_models.py\" --check";
                    psi.WorkingDirectory = appDir;
                    psi.UseShellExecute = false;
                    psi.CreateNoWindow = true;
                    psi.RedirectStandardOutput = true;
                    psi.StandardOutputEncoding = Encoding.UTF8;
                    ApplyPortableEnvironment(psi, appDir);

                    Dictionary<string, string> statusMap = new Dictionary<string, string>();
                    using (Process p = Process.Start(psi))
                    {
                        string output = p.StandardOutput.ReadToEnd();
                        p.WaitForExit();
                        string[] lines = output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                        foreach (string line in lines)
                        {
                            int eq = line.IndexOf('=');
                            if (eq > 0) statusMap[line.Substring(0, eq).Trim()] = line.Substring(eq + 1).Trim();
                        }
                    }

                    Dispatcher.BeginInvoke(new Action(delegate
                    {
                        foreach (ModelOption opt in _modelOptions)
                        {
                            string st;
                            if (statusMap.TryGetValue(opt.Key, out st) && st == "PRESENT")
                            {
                                opt.Badge.Background = BrushHex("#14532D");
                                opt.BadgeText.Foreground = BrushHex("#86EFAC");
                                opt.BadgeText.Text = "Downloaded";
                                opt.Box.IsChecked = false;
                            }
                            else
                            {
                                opt.Badge.Background = BrushHex("#1E293B");
                                opt.BadgeText.Foreground = BrushHex("#94A3B8");
                                opt.BadgeText.Text = "Download";
                            }
                        }
                    }));
                }
                catch { }
            });
        }

        private void OnBrowseClick(object sender, RoutedEventArgs e)
        {
            using (WinForms.FolderBrowserDialog fbd = new WinForms.FolderBrowserDialog())
            {
                fbd.Description = "Select folder where Webcomic Translator will be installed";
                if (Directory.Exists(_txtInstallDir.Text.Trim()))
                    fbd.SelectedPath = _txtInstallDir.Text.Trim();
                if (fbd.ShowDialog() == WinForms.DialogResult.OK)
                {
                    _txtInstallDir.Text = fbd.SelectedPath;
                    UpdateDiskSpaceLabel();
                    RefreshInstalledIndicators();
                }
            }
        }

        private async void OnInstallAndStartClick(object sender, RoutedEventArgs e)
        {
            if (_isInstalling) return;

            string appDir = _txtInstallDir.Text.Trim();
            if (string.IsNullOrEmpty(appDir))
            {
                MessageBox.Show("Please choose an installation folder.", "Validation", MessageBoxButton.OK, MessageBoxImage.Warning);
                return;
            }

            bool doExtract = _chkExtractPayload.IsChecked == true;
            bool doPythonCore = _chkPythonCore.IsChecked == true;
            bool useCuda = _radCuda.IsChecked == true;
            bool doTranslators = _chkPkgTranslators.IsChecked == true;
            bool doExtraOcr = _chkPkgExtraOcr.IsChecked == true;
            bool doPpocr = _chkPkgPpocr.IsChecked == true;
            bool doVlm = _chkPkgVlm.IsChecked == true;

            List<string> selectedModels = new List<string>();
            foreach (ModelOption opt in _modelOptions)
            {
                if (opt.Box.IsChecked == true) selectedModels.Add(opt.Key);
            }

            _isInstalling = true;
            _setupCts = new CancellationTokenSource();
            CancellationToken ct = _setupCts.Token;
            SetSetupUiEnabled(false);
            ToggleSetupLog(true);
            _progressSetup.Value = 2;

            try
            {
                await Task.Run(delegate
                {
                    RunSetupPipeline(appDir, doExtract, doPythonCore, useCuda, doTranslators, doExtraOcr, doPpocr, doVlm, selectedModels, ct);
                }, ct);

                SetSetupProgress(100, "Setup complete! Starting Webcomic Translator...");
                SaveInstallPath(appDir);
                RefreshInstalledIndicators();

                SwitchView(false);
                if (!_isRunning) StartServers(appDir);
            }
            catch (OperationCanceledException)
            {
                AppendSetupLog("[CANCELLED] Setup cancelled by user.");
                SetSetupProgress(0, "Setup cancelled.");
                RefreshInstalledIndicators();
            }
            catch (Exception ex)
            {
                if (ct.IsCancellationRequested)
                {
                    AppendSetupLog("[CANCELLED] Setup cancelled by user.");
                    SetSetupProgress(0, "Setup cancelled.");
                    RefreshInstalledIndicators();
                }
                else
                {
                    AppendSetupLog("[ERROR] Setup failed: " + ex.Message);
                    SetSetupProgress(0, "Setup failed — check the log below.");
                    MessageBox.Show("Setup encountered an error:\n\n" + ex.Message, "Setup Error", MessageBoxButton.OK, MessageBoxImage.Error);
                }
            }
            finally
            {
                _isInstalling = false;
                if (_setupCts != null) { _setupCts.Dispose(); _setupCts = null; }
                SetSetupUiEnabled(true);
            }
        }

        private void OnCancelSetupClick(object sender, RoutedEventArgs e)
        {
            if (!_isInstalling) return;
            _btnCancelSetup.IsEnabled = false;
            _btnCancelSetup.Content = "Cancelling...";
            SetSetupProgress((int)_progressSetup.Value, "Cancelling active download/install...");
            AppendSetupLog("[CANCEL] Stopping active download/install...");
            CancelActiveSetupOperations();
        }

        private void CancelActiveSetupOperations()
        {
            try
            {
                if (_setupCts != null && !_setupCts.IsCancellationRequested)
                    _setupCts.Cancel();
            }
            catch { }

            lock (_setupLock)
            {
                if (_activeWebClient != null)
                {
                    try { _activeWebClient.CancelAsync(); } catch { }
                }
                if (_activeSetupProc != null)
                {
                    KillProcessTree(_activeSetupProc);
                    _activeSetupProc = null;
                }
            }
        }

        private void RunSetupPipeline(
            string appDir,
            bool doExtract,
            bool doPythonCore,
            bool useCuda,
            bool doTranslators,
            bool doExtraOcr,
            bool doPpocr,
            bool doVlm,
            List<string> selectedModels,
            CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            Directory.CreateDirectory(appDir);
            SaveInstallPath(appDir);

            string[] dirs = new string[] {
                "input", "output", "logs", "temp", "config", "runtime",
                "memory", "memory\\global", "memory\\series",
                "models", "models\\detection", "models\\ocr", "models\\inpainting",
                "models\\font", "models\\upscaling", "models\\translation",
                "models\\translation\\base", "models\\translation\\finetuned", "models\\cache"
            };
            foreach (string d in dirs) Directory.CreateDirectory(System.IO.Path.Combine(appDir, d));

            if (doExtract || !IsProjectDir(appDir))
            {
                ct.ThrowIfCancellationRequested();
                SetSetupProgress(8, "Extracting bundled project files...");
                ExtractEmbeddedPayload(appDir);
            }

            string cfgPath = System.IO.Path.Combine(appDir, "config", "settings.yaml");
            string cfgExample = System.IO.Path.Combine(appDir, "config", "settings.yaml.example");
            bool createdCfg = false;
            if (!File.Exists(cfgPath) && File.Exists(cfgExample))
            {
                File.Copy(cfgExample, cfgPath);
                createdCfg = true;
                AppendSetupLog("[CONFIG] Created default config/settings.yaml");
            }
            if (createdCfg && !useCuda && File.Exists(cfgPath))
            {
                string cfgText = File.ReadAllText(cfgPath, Encoding.UTF8);
                cfgText = cfgText.Replace("gpu_device: cuda", "gpu_device: cpu");
                File.WriteAllText(cfgPath, cfgText, Encoding.UTF8);
                AppendSetupLog("[CONFIG] Configured gpu_device: cpu in settings.yaml");
            }

            ct.ThrowIfCancellationRequested();
            string py = ResolvePython(appDir);
            if (string.IsNullOrEmpty(py) || doPythonCore)
            {
                if (string.IsNullOrEmpty(py))
                {
                    SetSetupProgress(18, "Downloading Portable Python 3.10.11...");
                    py = InstallPortablePython(appDir, ct);
                }
                else
                {
                    AppendSetupLog("[PYTHON] Reusing existing Python: " + py);
                }

                ct.ThrowIfCancellationRequested();
                SetSetupProgress(28, "Updating pip & installing Core Web UI dependencies...");
                RunCommand(py, "-m pip install --upgrade pip setuptools wheel --quiet", appDir, true, ct);
                RunCommand(py, "-m pip install -r requirements\\core.txt -c requirements\\constraints.txt", appDir, true, ct);
                RunCommand(py, "-m pip install \"httpx>=0.28.1\" \"huggingface_hub>=0.25.0\" -c requirements\\constraints.txt", appDir, true, ct);
            }

            ct.ThrowIfCancellationRequested();
            if (useCuda)
            {
                if (doPythonCore || !CheckPythonModule(py, appDir, "torch"))
                {
                    SetSetupProgress(42, "Installing PyTorch CUDA 12.6 + Vision ML layer...");
                    int rc = RunCommand(py, "-m pip install -r requirements\\ml-cuda.txt -c requirements\\constraints.txt", appDir, false, ct);
                    if (rc != 0)
                    {
                        AppendSetupLog("[WARNING] CUDA constraints install returned non-zero; trying fallback torch torchvision...");
                        RunCommand(py, "-m pip install torch torchvision -c requirements\\constraints.txt", appDir, true, ct);
                    }
                    RunCommand(py, "-m pip install --no-deps https://github.com/facebookresearch/segment-anything/archive/refs/heads/main.zip", appDir, false, ct);
                }
            }
            else
            {
                if (doPythonCore || !CheckPythonModule(py, appDir, "torch"))
                {
                    SetSetupProgress(42, "Installing CPU PyTorch + Vision ML layer...");
                    RunCommand(py, "-m pip install \"numpy==1.26.4\" \"protobuf<6.0.0\" \"torch>=2.6.0\" \"torchvision>=0.21.0\" \"safetensors>=0.4.5\" \"timm>=0.9.12\" \"kornia>=0.7.1\" \"einops>=0.7.0\" \"accelerate>=0.25.0\" \"ultralytics>=8.1.0\" \"rfdetr==1.7.0\" \"segmentation-models-pytorch>=0.3.3\" open_clip_torch torch-summary \"tensorboardX>=2.6.2.2\"", appDir, true, ct);
                    RunCommand(py, "-m pip install --no-deps https://github.com/facebookresearch/segment-anything/archive/refs/heads/main.zip", appDir, false, ct);
                }
            }

            ct.ThrowIfCancellationRequested();
            if (doPpocr && useCuda)
            {
                SetSetupProgress(55, "Installing PP-OCRv5 & PaddleOCR GPU...");
                RunCommand(py, "-m pip install -r requirements\\ocr-ppocr.txt -c requirements\\constraints.txt", appDir, false, ct);
            }
            else if (doPpocr && !useCuda)
            {
                SetSetupProgress(55, "Installing RapidOCR (CPU)...");
                RunCommand(py, "-m pip install \"rapidocr>=3.10.0\" \"numpy==1.26.4\" \"protobuf<6.0.0\"", appDir, false, ct);
            }

            ct.ThrowIfCancellationRequested();
            if (doVlm)
            {
                SetSetupProgress(63, "Installing Transformers / VLM OCR layer...");
                if (useCuda)
                    RunCommand(py, "-m pip install -r requirements\\ocr-vlm.txt -c requirements\\constraints.txt", appDir, false, ct);
                else
                    RunCommand(py, "-m pip install \"transformers>=4.57.0\" \"huggingface_hub>=0.25.0\" \"accelerate>=0.25.0\" \"peft>=0.9.0\" \"sentencepiece>=0.1.99\"", appDir, false, ct);
            }

            ct.ThrowIfCancellationRequested();
            if (doExtraOcr)
            {
                SetSetupProgress(70, "Installing Extra OCR engines...");
                if (useCuda)
                {
                    RunCommand(py, "-m pip install -r requirements\\ocr-extra.txt -c requirements\\constraints.txt", appDir, false, ct);
                    RunCommand(py, "-m pip uninstall -y onnxruntime", appDir, false, ct);
                    RunCommand(py, "-m pip install --force-reinstall --no-deps onnxruntime-gpu -c requirements\\constraints.txt", appDir, false, ct);
                }
                else
                {
                    RunCommand(py, "-m pip install --extra-index-url https://frederik-uni.github.io/manga-image-translator-rust/python/wheels/simple/ \"easyocr>=1.7.1\" \"manga-ocr>=0.1.11\" pororo-ocr \"onnxruntime>=1.17.0\" \"onnx>=1.15.0\" wget \"cython>=3.0.6\" rusty-manga-image-translator \"numpy==1.26.4\"", appDir, false, ct);
                }
            }

            ct.ThrowIfCancellationRequested();
            if (doTranslators)
            {
                SetSetupProgress(78, "Installing Translators & API clients...");
                RunCommand(py, "-m pip install -r requirements\\translators.txt -c requirements\\constraints.txt", appDir, false, ct);
            }

            ct.ThrowIfCancellationRequested();
            SetSetupProgress(84, "Initializing translation memory database...");
            RunCommand(py, "\"scripts\\setup_init_db.py\"", appDir, true, ct);

            ct.ThrowIfCancellationRequested();
            if (selectedModels.Count > 0)
            {
                SetSetupProgress(88, string.Format("Downloading {0} selected AI model(s)...", selectedModels.Count));
                string modelArg = string.Join(",", selectedModels.ToArray());
                RunCommand(py, "\"scripts\\download_selected_models.py\" --models \"" + modelArg + "\"", appDir, true, ct);
            }
            else
            {
                AppendSetupLog("[MODELS] No additional models selected.");
            }
        }

        private void ExtractEmbeddedPayload(string appDir)
        {
            Assembly asm = Assembly.GetExecutingAssembly();
            using (Stream stream = asm.GetManifestResourceStream(PayloadResourceName))
            {
                if (stream == null)
                    throw new InvalidOperationException("Embedded project payload not found in executable.");

                string tempZip = System.IO.Path.Combine(appDir, "temp", "_payload_extract.zip");
                using (FileStream fs = new FileStream(tempZip, FileMode.Create, FileAccess.Write))
                    stream.CopyTo(fs);

                try
                {
                    using (ZipArchive archive = ZipFile.OpenRead(tempZip))
                    {
                        foreach (ZipArchiveEntry entry in archive.Entries)
                        {
                            string rel = entry.FullName.Replace('/', '\\');
                            if (string.IsNullOrEmpty(entry.Name))
                            {
                                Directory.CreateDirectory(System.IO.Path.Combine(appDir, rel));
                                continue;
                            }

                            string destPath = System.IO.Path.Combine(appDir, rel);
                            if (File.Exists(destPath))
                            {
                                string lower = rel.ToLowerInvariant();
                                if (lower.Equals("config\\settings.yaml")
                                    || lower.StartsWith("input\\")
                                    || lower.StartsWith("output\\")
                                    || lower.StartsWith("memory\\series\\")
                                    || lower.EndsWith(".db"))
                                    continue;
                            }

                            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(destPath));
                            entry.ExtractToFile(destPath, true);
                        }
                    }
                    AppendSetupLog("[PAYLOAD] Project files extracted to " + appDir);
                }
                finally
                {
                    try { File.Delete(tempZip); } catch { }
                }
            }
        }

        private string InstallPortablePython(string appDir, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            string pyDir = System.IO.Path.Combine(appDir, "runtime", "python");
            Directory.CreateDirectory(pyDir);

            string zipPath = System.IO.Path.Combine(appDir, "temp", "python310.zip");
            string getPipPath = System.IO.Path.Combine(appDir, "temp", "get-pip.py");

            AppendSetupLog("[DOWNLOAD] Fetching Python 3.10.11 embeddable runtime...");
            DownloadFileWithCancel(PythonEmbedUrl, zipPath, ct);

            ct.ThrowIfCancellationRequested();
            AppendSetupLog("[PYTHON] Extracting Python 3.10.11...");
            using (ZipArchive archive = ZipFile.OpenRead(zipPath))
            {
                foreach (ZipArchiveEntry entry in archive.Entries)
                {
                    ct.ThrowIfCancellationRequested();
                    if (string.IsNullOrEmpty(entry.Name)) continue;
                    string dest = System.IO.Path.Combine(pyDir, entry.FullName.Replace('/', '\\'));
                    Directory.CreateDirectory(System.IO.Path.GetDirectoryName(dest));
                    entry.ExtractToFile(dest, true);
                }
            }
            try { File.Delete(zipPath); } catch { }

            string pthFile = System.IO.Path.Combine(pyDir, "python310._pth");
            File.WriteAllText(pthFile, "python310.zip\r\n.\r\n..\r\n..\\..\r\n\r\nimport site\r\n", Encoding.ASCII);

            string pyExe = System.IO.Path.Combine(pyDir, "python.exe");
            AppendSetupLog("[DOWNLOAD] Bootstrapping pip...");
            DownloadFileWithCancel(GetPipUrl, getPipPath, ct);
            RunCommand(pyExe, "\"" + getPipPath + "\" --quiet", appDir, true, ct);
            try { File.Delete(getPipPath); } catch { }

            File.WriteAllText(System.IO.Path.Combine(appDir, "runtime", ".python_path.txt"), ".\\runtime\\python\\python.exe\r\n", Encoding.ASCII);
            AppendSetupLog("[PYTHON] Portable Python 3.10.11 ready.");
            return pyExe;
        }

        private void DownloadFileWithCancel(string url, string destPath, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            using (WebClient wc = new WebClient())
            {
                lock (_setupLock) { _activeWebClient = wc; }
                CancellationTokenRegistration reg = ct.Register(delegate
                {
                    try { wc.CancelAsync(); } catch { }
                });
                try
                {
                    Task dlTask = wc.DownloadFileTaskAsync(new Uri(url), destPath);
                    dlTask.Wait(ct);
                }
                catch (AggregateException aex)
                {
                    if (ct.IsCancellationRequested)
                    {
                        try { File.Delete(destPath); } catch { }
                        throw new OperationCanceledException(ct);
                    }
                    throw aex.InnerException ?? aex;
                }
                finally
                {
                    reg.Dispose();
                    lock (_setupLock) { _activeWebClient = null; }
                }
            }
        }

        private bool CheckPythonModule(string py, string appDir, string moduleName)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = py;
                psi.Arguments = "-c \"import " + moduleName + "\"";
                psi.WorkingDirectory = appDir;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                ApplyPortableEnvironment(psi, appDir);
                using (Process p = Process.Start(psi))
                {
                    p.WaitForExit();
                    return p.ExitCode == 0;
                }
            }
            catch { return false; }
        }

        private int RunCommand(string fileName, string arguments, string workDir, bool throwOnError, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            AppendSetupLog("> " + System.IO.Path.GetFileName(fileName) + " " + arguments);
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = fileName;
            psi.Arguments = arguments;
            psi.WorkingDirectory = workDir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;
            ApplyPortableEnvironment(psi, workDir);

            using (Process proc = new Process())
            {
                proc.StartInfo = psi;
                proc.OutputDataReceived += delegate(object s, DataReceivedEventArgs ev)
                {
                    if (!string.IsNullOrEmpty(ev.Data)) AppendSetupLog(ev.Data);
                };
                proc.ErrorDataReceived += delegate(object s, DataReceivedEventArgs ev)
                {
                    if (!string.IsNullOrEmpty(ev.Data)) AppendSetupLog(ev.Data);
                };

                lock (_setupLock) { _activeSetupProc = proc; }
                CancellationTokenRegistration reg = ct.Register(delegate
                {
                    KillProcessTree(proc);
                });

                try
                {
                    proc.Start();
                    proc.BeginOutputReadLine();
                    proc.BeginErrorReadLine();
                    proc.WaitForExit();
                    ct.ThrowIfCancellationRequested();
                    if (throwOnError && proc.ExitCode != 0)
                        throw new Exception("Command failed (exit code " + proc.ExitCode + "): " + arguments);
                    return proc.ExitCode;
                }
                finally
                {
                    reg.Dispose();
                    lock (_setupLock)
                    {
                        if (_activeSetupProc == proc) _activeSetupProc = null;
                    }
                }
            }
        }

        private void OnStartStopClick(object sender, RoutedEventArgs e)
        {
            if (_isRunning)
            {
                StopServers();
            }
            else
            {
                string appDir = _txtInstallDir.Text.Trim();
                if (!IsProjectDir(appDir) || string.IsNullOrEmpty(ResolvePython(appDir)))
                {
                    MessageBox.Show("Project or Python runtime is not installed yet in:\n" + appDir + "\n\nPlease complete Setup & Downloads first.", "Setup Required", MessageBoxButton.OK, MessageBoxImage.Information);
                    SwitchView(true);
                    return;
                }
                StartServers(appDir);
            }
        }

        private void StartServers(string appDir)
        {
            if (_isRunning) return;

            string py = ResolvePython(appDir);
            if (string.IsNullOrEmpty(py))
            {
                AppendServerLog("[ERROR] Python runtime not found in " + appDir);
                return;
            }

            _isRunning = true;
            _btnStartStop.Content = "Stop Web App";
            _btnStartStop.Background = BrushHex("#DC2626");
            _btnStartStop.BorderBrush = BrushHex("#EF4444");
            _txtLaunchWorkspace.Text = "Workspace: " + appDir;
            _txtLaunchPython.Text = "Python: " + py;

            string tempDir = System.IO.Path.Combine(appDir, "temp");
            Directory.CreateDirectory(tempDir);

            AppendServerLog("[START] Starting Detection API (:8000)...");
            _procApi = StartChildProcess(py, "\"web\\api.py\"", appDir, tempDir, "[API] ");
            _dotApi.Fill = BrushHex("#22C55E");
            _txtApiStatus.Text = "Detection API (:8000): Running";
            _txtApiStatus.Foreground = BrushHex("#86EFAC");

            AppendServerLog("[START] Starting Flask Web UI (:5000)...");
            _procWeb = StartChildProcess(py, "\"web\\app.py\"", appDir, tempDir, "[WEB] ");
            _dotWeb.Fill = BrushHex("#F59E0B");
            _txtWebStatus.Text = "Web UI (:5000): Starting...";
            _txtWebStatus.Foreground = BrushHex("#FDE68A");

            if (_chkStartNgrok.IsChecked == true)
            {
                AppendServerLog("[START] Starting ngrok tunnel...");
                _procNgrok = StartChildProcess("cmd.exe", "/c npx ngrok http 5000 --domain=cod-concave-glucose.ngrok-free.dev", appDir, tempDir, "[NGROK] ");
            }

            bool openBrowser = _chkAutoOpenBrowser.IsChecked == true;
            Task.Run(delegate
            {
                bool ready = WaitForLocalServer("http://127.0.0.1:5000/", 60);
                if (_closing || !_isRunning) return;
                Dispatcher.BeginInvoke(new Action(delegate
                {
                    if (!_isRunning) return;
                    if (ready)
                    {
                        _dotWeb.Fill = BrushHex("#22C55E");
                        _txtWebStatus.Text = "Web UI (:5000): Running";
                        _txtWebStatus.Foreground = BrushHex("#86EFAC");
                        AppendServerLog("[READY] Web UI is live at http://localhost:5000");
                        if (openBrowser) OpenBrowser("http://localhost:5000");
                    }
                    else
                    {
                        _dotWeb.Fill = BrushHex("#EF4444");
                        _txtWebStatus.Text = "Web UI (:5000): Check Logs";
                        _txtWebStatus.Foreground = BrushHex("#FCA5A5");
                    }
                }));
            });
        }

        private Process StartChildProcess(string exe, string args, string workDir, string tempDir, string prefix)
        {
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = exe;
            psi.Arguments = args;
            psi.WorkingDirectory = workDir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;
            ApplyPortableEnvironment(psi, workDir);

            Process p = new Process();
            p.StartInfo = psi;
            p.OutputDataReceived += delegate(object s, DataReceivedEventArgs ev)
            {
                if (!string.IsNullOrEmpty(ev.Data)) AppendServerLog(prefix + ev.Data);
            };
            p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs ev)
            {
                if (!string.IsNullOrEmpty(ev.Data)) AppendServerLog(prefix + ev.Data);
            };
            p.Start();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            return p;
        }

        private bool WaitForLocalServer(string url, int timeoutSeconds)
        {
            DateTime deadline = DateTime.UtcNow.AddSeconds(timeoutSeconds);
            while (DateTime.UtcNow < deadline && _isRunning && !_closing)
            {
                try
                {
                    HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
                    req.Timeout = 1500;
                    req.Method = "GET";
                    using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse()) return true;
                }
                catch (WebException wex)
                {
                    if (wex.Response != null) return true;
                }
                catch { }
                Thread.Sleep(750);
            }
            return false;
        }

        private void StopServers()
        {
            AppendServerLog("[STOP] Stopping background servers...");
            KillProcessTree(_procNgrok); _procNgrok = null;
            KillProcessTree(_procWeb); _procWeb = null;
            KillProcessTree(_procApi); _procApi = null;

            _isRunning = false;
            if (!_closing)
            {
                _btnStartStop.Content = "Start Web App";
                _btnStartStop.Background = BrushHex("#16A34A");
                _btnStartStop.BorderBrush = BrushHex("#22C55E");
                _dotApi.Fill = BrushHex("#64748B");
                _txtApiStatus.Text = "Detection API (:8000): Stopped";
                _txtApiStatus.Foreground = BrushHex("#CBD5E1");
                _dotWeb.Fill = BrushHex("#64748B");
                _txtWebStatus.Text = "Web UI (:5000): Stopped";
                _txtWebStatus.Foreground = BrushHex("#CBD5E1");
            }
            AppendServerLog("[STOP] All servers stopped.");
        }

        private void KillProcessTree(Process proc)
        {
            if (proc == null) return;
            try
            {
                if (!proc.HasExited)
                {
                    ProcessStartInfo psi = new ProcessStartInfo("taskkill", "/PID " + proc.Id + " /T /F");
                    psi.CreateNoWindow = true;
                    psi.UseShellExecute = false;
                    using (Process tk = Process.Start(psi)) tk.WaitForExit(4000);
                }
            }
            catch { }
            try { proc.Dispose(); } catch { }
        }

        private void OnRunBatchClick(object sender, RoutedEventArgs e)
        {
            string appDir = _txtInstallDir.Text.Trim();
            string py = ResolvePython(appDir);
            if (string.IsNullOrEmpty(py))
            {
                MessageBox.Show("Please run Setup first.", "Python Missing", MessageBoxButton.OK, MessageBoxImage.Warning);
                return;
            }
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = "cmd.exe";
            psi.Arguments = "/k \"\"" + py + "\" core\\batch_processor.py\"";
            psi.WorkingDirectory = appDir;
            psi.UseShellExecute = false;
            ApplyPortableEnvironment(psi, appDir);
            Process.Start(psi);
        }

        private void ApplyPortableEnvironment(ProcessStartInfo psi, string appDir)
        {
            string tempDir = System.IO.Path.Combine(appDir, "temp");
            string pipCacheDir = System.IO.Path.Combine(tempDir, "pip-cache");
            string npmCacheDir = System.IO.Path.Combine(tempDir, "npm-cache");
            string ultraDir = System.IO.Path.Combine(tempDir, "ultralytics");
            string mplDir = System.IO.Path.Combine(tempDir, "matplotlib");

            string modelsDir = System.IO.Path.Combine(appDir, "models");
            string cacheDir = System.IO.Path.Combine(modelsDir, "cache");
            string hfDir = System.IO.Path.Combine(cacheDir, "hf");
            string hfXetDir = System.IO.Path.Combine(hfDir, "xet");
            string torchDir = System.IO.Path.Combine(cacheDir, "torch");
            string paddleDir = System.IO.Path.Combine(cacheDir, "paddle");
            string easyOcrDir = System.IO.Path.Combine(modelsDir, "ocr", "easyocr");
            string configDir = System.IO.Path.Combine(appDir, "config");

            string[] ensureDirs = new string[] {
                tempDir, pipCacheDir, cacheDir, hfDir, hfXetDir, torchDir, paddleDir, easyOcrDir, configDir
            };
            foreach (string d in ensureDirs)
            {
                try { Directory.CreateDirectory(d); } catch { }
            }

            // Force all temp, pip, npm, and AI model caches inside appDir (never C:\Users\...\AppData or .cache)
            psi.EnvironmentVariables["TEMP"] = tempDir;
            psi.EnvironmentVariables["TMP"] = tempDir;
            psi.EnvironmentVariables["TMPDIR"] = tempDir;
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
            psi.EnvironmentVariables["PIP_NO_WARN_SCRIPT_LOCATION"] = "1";
            psi.EnvironmentVariables["PIP_NO_CACHE_DIR"] = "1";
            psi.EnvironmentVariables["PIP_CACHE_DIR"] = pipCacheDir;
            psi.EnvironmentVariables["npm_config_cache"] = npmCacheDir;
            psi.EnvironmentVariables["XDG_CACHE_HOME"] = cacheDir;
            psi.EnvironmentVariables["XDG_CONFIG_HOME"] = configDir;
            psi.EnvironmentVariables["MIT_MODELS_DIR"] = modelsDir;
            psi.EnvironmentVariables["HF_HOME"] = hfDir;
            psi.EnvironmentVariables["HF_HUB_CACHE"] = hfDir;
            psi.EnvironmentVariables["HUGGINGFACE_HUB_CACHE"] = hfDir;
            psi.EnvironmentVariables["HF_XET_CACHE"] = hfXetDir;
            psi.EnvironmentVariables["TORCH_HOME"] = torchDir;
            psi.EnvironmentVariables["PPOCR_HOME"] = paddleDir;
            psi.EnvironmentVariables["PADDLE_HOME"] = paddleDir;
            psi.EnvironmentVariables["PADDLEX_HOME"] = paddleDir;
            psi.EnvironmentVariables["HUB_HOME"] = paddleDir;
            psi.EnvironmentVariables["EASYOCR_MODULE_PATH"] = easyOcrDir;
            psi.EnvironmentVariables["YOLO_CONFIG_DIR"] = ultraDir;
            psi.EnvironmentVariables["MPLCONFIGDIR"] = mplDir;
        }

        private void OpenSubFolder(string sub)
        {
            string p = System.IO.Path.Combine(_txtInstallDir.Text.Trim(), sub);
            Directory.CreateDirectory(p);
            Process.Start("explorer.exe", p);
        }

        private void OpenBrowser(string url)
        {
            try { Process.Start(url); } catch { }
        }

        private void OnWindowClosing(object sender, System.ComponentModel.CancelEventArgs e)
        {
            _closing = true;
            CancelActiveSetupOperations();
            StopServers();
        }

        private void SetSetupUiEnabled(bool enabled)
        {
            Dispatcher.BeginInvoke(new Action(delegate
            {
                _btnInstallStart.IsEnabled = enabled;
                _btnInstallStart.Content = enabled ? "Download Selected & Start App" : "Installing...";
                _btnCancelSetup.Visibility = enabled ? Visibility.Collapsed : Visibility.Visible;
                _btnCancelSetup.IsEnabled = !enabled;
                _btnCancelSetup.Content = "Cancel";
                _btnBrowse.IsEnabled = enabled;
                _btnScan.IsEnabled = enabled;
                _txtInstallDir.IsEnabled = enabled;
            }));
        }

        private void SetSetupProgress(int val, string status)
        {
            Dispatcher.BeginInvoke(new Action(delegate
            {
                _progressSetup.Value = Math.Max(0, Math.Min(100, val));
                _txtSetupStatus.Text = status;
            }));
        }

        private void AppendSetupLog(string line)
        {
            AppendLog(_txtSetupLog, line);
        }

        private void AppendServerLog(string line)
        {
            AppendLog(_txtServerLog, line);
        }

        private void AppendLog(TextBox box, string line)
        {
            if (_closing) return;
            Dispatcher.BeginInvoke(new Action(delegate
            {
                if (_closing) return;
                if (box.Text.Length > 250000) box.Clear();
                box.AppendText(line + Environment.NewLine);
                box.ScrollToEnd();
            }));
        }
    }
}
