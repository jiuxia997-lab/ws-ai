using System;
using System.IO;
using System.Net.Sockets;
using System.Text;

namespace WsTrain
{
    public static class Bridge
    {
        private static TcpClient _client;
        private static StreamReader _reader;
        private static StreamWriter _writer;
        private static readonly object _lock = new object();

        public static int Port = 5555;

        public static string Ask(string json)
        {
            lock (_lock)
            {
                try
                {
                    if (_client == null || !_client.Connected) Connect();
                    if (_client == null) return null;
                    _writer.WriteLine(json);
                    _writer.Flush();
                    return _reader.ReadLine();
                }
                catch
                {
                    Close();
                    return null;
                }
            }
        }

        private static void Connect()
        {
            Close();
            try
            {
                var c = new TcpClient();
                var ar = c.BeginConnect("127.0.0.1", Port, null, null);
                if (!ar.AsyncWaitHandle.WaitOne(250)) { c.Close(); return; }
                c.EndConnect(ar);
                c.NoDelay = true;
                var s = c.GetStream();
                s.ReadTimeout = 10000;
                s.WriteTimeout = 10000;
                _client = c;
                _reader = new StreamReader(s, new UTF8Encoding(false));
                _writer = new StreamWriter(s, new UTF8Encoding(false)) { AutoFlush = true };
            }
            catch
            {
                Close();
            }
        }

        public static void Close()
        {
            try { _reader?.Dispose(); } catch { }
            try { _writer?.Dispose(); } catch { }
            try { _client?.Close(); } catch { }
            _reader = null; _writer = null; _client = null;
        }

        public static bool Connected
        {
            get { try { return _client != null && _client.Connected; } catch { return false; } }
        }
    }
}
