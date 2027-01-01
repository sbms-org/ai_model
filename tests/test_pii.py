import unittest

from app.pii import detect_pii, has_pii_placeholder, redact_pii


class PiiTests(unittest.TestCase):
    def test_detects_and_redacts_email_url_handle_phone(self):
        text = "Email me at jane.doe@example.com, see https://example.com/a, ping @jane_d or call +251 911 223 344."
        kinds = detect_pii(text)
        for kind in ("email", "url", "handle", "phone"):
            self.assertIn(kind, kinds)
        redacted = redact_pii(text)
        self.assertIn("[email]", redacted)
        self.assertIn("[url]", redacted)
        self.assertIn("[handle]", redacted)
        self.assertIn("[phone]", redacted)
        self.assertNotIn("jane.doe@example.com", redacted)
        self.assertNotIn("911", redacted)
        self.assertTrue(has_pii_placeholder(redacted))

    def test_plain_text_is_unchanged_and_has_no_pii(self):
        text = "Very professional and tidy. He arrived on time and charged a fair price."
        self.assertEqual(detect_pii(text), [])
        self.assertEqual(redact_pii(text), text)
        self.assertFalse(has_pii_placeholder(text))

    def test_dates_and_short_numbers_are_not_phone_numbers(self):
        text = "Booked on 2026-01-01 and finished in 2 hours."
        self.assertEqual(detect_pii(text), [])
        self.assertEqual(redact_pii(text), text)

    def test_local_phone_and_long_account_numbers(self):
        self.assertEqual(detect_pii("Call 0911223344 today"), ["phone"])
        self.assertEqual(detect_pii("Account 123456789012 was charged"), ["phone"])
        self.assertIn("[phone]", redact_pii("Call 0911223344 today"))


if __name__ == "__main__":
    unittest.main()
