# Security model

Each hub generates its own device key at first boot and never sends it off the
device. Traffic to the local interface is encrypted with TLS 1.3 using a
self-signed certificate that the owner can replace.

Event history is stored encrypted at rest with AES-256. Telemetry is off by
default; when it is turned on, only crash counters and firmware version are
sent, never device names or automation contents.

Remote access through the Atlas Cloud plan uses a relay that cannot read
payloads. Accounts support two-factor authentication with a time-based code.
