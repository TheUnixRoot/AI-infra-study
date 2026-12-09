"""La subida desde la instancia debe usar trozos de 64 MiB: con los 8 MiB por defecto, Scaleway (max. 1000 partes) rechaza todo fichero de mas de ~7,8 GiB (incidente del 2026-12-09)."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

TPL = Path(__file__).resolve().parents[1] / "infra" / "scaleway-train" / "user_data.sh.tftpl"
CR = bytes([13])                                    # retorno de carro, sin escribir el escape (los editores/shells lo convierten)


class TestUserDataMultipart(unittest.TestCase):
    def setUp(self):
        self.txt = TPL.read_text(encoding="utf-8")

    def test_config_file_sets_a_chunk_that_allows_files_of_tens_of_gib(self):
        m = re.search(r"multipart_chunksize\s*=\s*(\d+)MB", self.txt)
        self.assertIsNotNone(m, "falta multipart_chunksize en la configuracion de aws")
        chunk_mib = int(m.group(1))
        self.assertGreaterEqual(chunk_mib * 1000 / 1024, 40.0, "con 1000 partes el fichero maximo debe superar los 40 GiB (un estado de 24 GiB y un BF16 de 26 GiB)")

    def test_config_is_written_before_the_wrapper_and_the_wrapper_uses_it(self):
        self.assertLess(self.txt.index("cat > /opt/train/aws_config"), self.txt.index("cat > /usr/local/bin/b2b-s3"))
        wrapper = self.txt[self.txt.index("cat > /usr/local/bin/b2b-s3"):self.txt.index("chmod +x /usr/local/bin/b2b-s3")]
        self.assertIn("AWS_CONFIG_FILE=/opt/train/aws_config", wrapper)
        self.assertIn("-v /opt/train:/opt/train", wrapper)                       # el contenedor ve el fichero de configuracion

    def test_template_has_unix_line_endings(self):
        self.assertNotIn(CR, TPL.read_bytes(), "el script corre en Linux: CRLF lo rompe")

    def test_the_sync_still_excludes_temp_files_and_keeps_ptstate(self):
        sync = next(l for l in self.txt.splitlines() if "b2b-s3 sync /opt/train/out/" in l)
        self.assertNotIn('--exclude "*.ptstate"', sync)                         # los estados de entrenamiento SI deben subir
        self.assertIn('--exclude "*.tmp"', sync)


if __name__ == "__main__":
    unittest.main()
