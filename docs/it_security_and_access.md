# IT Security, Passwords & Access Policy

## Password Requirements
All corporate accounts must use a unique passphrase of at least **14 characters** (mixing upper/lowercase letters, numbers, and symbols). Passwords must never be shared via Slack, email, or chat, and must not be reused across personal websites. Acme Corp recommends using the company-managed **1Password** vault.

## Multi-Factor Authentication (MFA)
**MFA is mandatory** for SSO (Okta), email, VPN, GitHub, cloud consoles, and HR/Finance portals. Employees must enroll either a hardware security key (YubiKey) or an authenticator app. SMS-based 2FA is prohibited for production infrastructure access.

## VPN & Remote Connectivity
Employees must connect to the **Acme GlobalProtect VPN** whenever accessing internal databases, admin panels, or staging environments from outside an Acme office, especially on public Wi-Fi networks. If VPN drops repeatedly, verify your client version is 6.2+ and restart the GlobalProtect service; if unresolved, submit an IT ticket.

## Phishing & Security Incident Reporting
Suspected phishing emails, lost/stolen laptops, or accidental credential exposure must be reported to **IT Security within 15 minutes** by opening a **Critical** priority IT ticket or contacting the security desk. Do not forward suspicious attachments.

## Software Approval & Shadow IT
Employees may only install software listed in the **Approved Software Catalog** (Self Service / Company Portal). Installing unapproved browser extensions, cracked software, or uploading confidential company data to unauthorized external AI tools is strictly prohibited.

## Screen Lock & Clean Desk
Devices automatically lock after **5 minutes** of inactivity. Employees must manually lock their screens (`Win+L` or `Cmd+Ctrl+Q`) when stepping away from their desks.
