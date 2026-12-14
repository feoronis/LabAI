using System;
using System.Drawing;
using System.IO;
using System.Windows.Forms;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;

namespace FaceDetectionApp
{
    public class MainForm : Form
    {
        private PictureBox _pictureBox;
        private Button _btnStart;
        private Button _btnStop;
        private NumericUpDown _cameraIndexSelector;
        private Label _lblCamera;
        private Timer _timer;

        private VideoCapture _capture;
        private bool _isProcessing = false;
        private CascadeClassifier _faceCascade;
        private CascadeClassifier _eyeCascade;

        public MainForm()
        {
            InitializeComponents();
            LoadCascades();
        }

        private void InitializeComponents()
        {
            Text = "Поиск лиц и глаз (EmguCV 4.13)";
            ClientSize = new Size(800, 600);
            StartPosition = FormStartPosition.CenterScreen;

            Panel panelControls = new Panel
            {
                Dock = DockStyle.Bottom,
                Height = 50
            };

            _lblCamera = new Label
            {
                Text = "Камера №:",
                Location = new Point(12, 16),
                AutoSize = true
            };

            _cameraIndexSelector = new NumericUpDown
            {
                Location = new Point(80, 14),
                Width = 45,
                Minimum = 0,
                Maximum = 5,
                Value = 0
            };

            _btnStart = new Button
            {
                Text = "Старт камеры",
                Location = new Point(140, 10),
                Size = new Size(120, 30)
            };
            _btnStart.Click += BtnStart_Click;

            _btnStop = new Button
            {
                Text = "Стоп",
                Location = new Point(270, 10),
                Size = new Size(90, 30),
                Enabled = false
            };
            _btnStop.Click += BtnStop_Click;

            panelControls.Controls.Add(_lblCamera);
            panelControls.Controls.Add(_cameraIndexSelector);
            panelControls.Controls.Add(_btnStart);
            panelControls.Controls.Add(_btnStop);

            _pictureBox = new PictureBox
            {
                Dock = DockStyle.Fill,
                SizeMode = PictureBoxSizeMode.Zoom,
                BackColor = Color.Black
            };

            Controls.Add(_pictureBox);
            Controls.Add(panelControls);

            _timer = new Timer { Interval = 33 };
            _timer.Tick += Timer_Tick;

            FormClosing += MainForm_FormClosing;
        }

        private void LoadCascades()
        {
            string cascadeDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "cascades");
            string facePath = Path.Combine(cascadeDir, "haarcascade_frontalface_default.xml");
            string eyePath = Path.Combine(cascadeDir, "haarcascade_eye.xml");

            if (File.Exists(facePath) && File.Exists(eyePath))
            {
                _faceCascade = new CascadeClassifier(facePath);
                _eyeCascade = new CascadeClassifier(eyePath);
            }
            else
            {
                throw new FileNotFoundException("Каскады не найдены по пути: " + cascadeDir);
            }
        }

        private void BtnStart_Click(object sender, EventArgs e)
        {
            int cameraIndex = (int)_cameraIndexSelector.Value;

            if (_capture == null)
            {
                try
                {
                    // Подключаемся к камере с дефолтным API без принудительного изменения разрешения
                    _capture = new VideoCapture(cameraIndex);
                    
                    if (!_capture.IsOpened)
                    {
                        MessageBox.Show($"Не удалось открыть камеру с индексом {cameraIndex}. Попробуйте сменить номер камеры.");
                        _capture.Dispose();
                        _capture = null;
                        return;
                    }
                }
                catch (Exception ex)
                {
                    MessageBox.Show("Ошибка подключения к камере: " + ex.Message);
                    return;
                }
            }

            _cameraIndexSelector.Enabled = false;
            _btnStart.Enabled = false;
            _btnStop.Enabled = true;
            _timer.Start();
        }

        private void BtnStop_Click(object sender, EventArgs e)
        {
            StopCamera();
        }

        private void StopCamera()
        {
            _timer.Stop();
            if (_capture != null)
            {
                _capture.Dispose();
                _capture = null;
            }
            _cameraIndexSelector.Enabled = true;
            _btnStart.Enabled = true;
            _btnStop.Enabled = false;
            Text = "Поиск лиц и глаз (EmguCV 4.13) — Остановлено";
        }

        private void Timer_Tick(object sender, EventArgs e)
        {
            if (_isProcessing || _capture == null) return;
            _isProcessing = true;

            try
            {
                using (Mat rawFrame = _capture.QueryFrame())
                {
                    if (rawFrame == null || rawFrame.IsEmpty || rawFrame.Height < 10)
                        return;

                    // Выводим реальный размер кадра в заголовок окна для контроля
                    Text = $"Камера активна — {rawFrame.Width}x{rawFrame.Height}";

                    // Масштабируем кадр до комфортного размера, если камера выдает 1080p
                    Mat currentFrame = rawFrame;
                    bool needDispose = false;

                    if (rawFrame.Width > 2000)
                    {
                        currentFrame = new Mat();
                        int newHeight = (int)(rawFrame.Height * (640.0 / rawFrame.Width));
                        CvInvoke.Resize(rawFrame, currentFrame, new Size(640, newHeight));
                        needDispose = true;
                    }

                    try
                    {
                        // Обработка кадра
                        using (Mat grayFrame = new Mat())
                        {
                            CvInvoke.CvtColor(currentFrame, grayFrame, ColorConversion.Bgr2Gray);
                            CvInvoke.EqualizeHist(grayFrame, grayFrame);

                            // Поиск лиц
                            Rectangle[] faces = _faceCascade.DetectMultiScale(
                                grayFrame, 
                                1.15, 
                                4, 
                                new Size(30, 30)
                            );

                            foreach (var face in faces)
                            {
                                // Белая рамка вокруг лица
                                CvInvoke.Rectangle(currentFrame, face, new MCvScalar(255, 255, 255), 2);

                                // Поиск глаз внутри лица
                                using (Mat faceRegion = new Mat(grayFrame, face))
                                {
                                    Rectangle[] eyes = _eyeCascade.DetectMultiScale(
                                        faceRegion, 
                                        1.15, 
                                        5, 
                                        new Size(15, 15)
                                    );

                                    foreach (var eye in eyes)
                                    {
                                        Rectangle eyeRect = eye;
                                        eyeRect.Offset(face.X, face.Y);
                                        // Красная рамка вокруг глаз
                                        CvInvoke.Rectangle(currentFrame, eyeRect, new MCvScalar(0, 0, 255), 2);
                                    }
                                }
                            }
                        }

                        // Отображаем кадр в окне
                        Image oldImg = _pictureBox.Image;
                        _pictureBox.Image = currentFrame.ToBitmap();
                        oldImg?.Dispose();
                    }
                    finally
                    {
                        if (needDispose)
                        {
                            currentFrame.Dispose();
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine("Ошибка обработки: " + ex.Message);
            }
            finally
            {
                _isProcessing = false;
            }
        }

        private void MainForm_FormClosing(object sender, FormClosingEventArgs e)
        {
            StopCamera();
        }
    }
}