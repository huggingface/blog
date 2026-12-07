---
title: "Rotating our SSH host keys, and post-quantum SSH on the Hub"
thumbnail: /blog/assets/ssh-post-quantum/thumbnail.png
authors:
- user: XciD
---

# Rotating our SSH host keys, and post-quantum SSH on the Hub

<!-- TODO(Adrien): cutover time, new fingerprints, known_hosts lines, ML-DSA availability. -->
<!-- TODO(Adrien): update https://huggingface.co/docs/hub/security-git-ssh at the same time (it still lists the removed DSA host key). -->

On **[DATE TBD] at [TIME TBD] UTC**, we will rotate the SSH host keys of `hf.co`, the server behind Git over SSH on the Hub (`git@hf.co:` remotes). The new set includes a post-quantum host key. We are also adding support for post-quantum SSH keys on your account.

## Who is affected

You are affected if you use Git over SSH with the Hub, on your machine or in CI. Run `git remote -v` in your repository: if the remote starts with `git@hf.co:`, read on. If it starts with `https://huggingface.co/`, nothing changes for you.

SSH access to Spaces (`ssh.hf.space`) and Jobs (`ssh.hf.jobs`), including through the `hf` CLI, keeps its current host keys. <!-- TODO(Adrien): update if ssh.hf.space / ssh.hf.jobs rotate too. -->

Tokens and HTTPS access are not affected.

## What changes

On [DATE TBD] at [TIME TBD] UTC:

- the host keys of `hf.co` change, and a new `ssh-mldsa44-ed25519` host key is added;
- `hf.co`, `ssh.hf.space` and `ssh.hf.jobs` refuse RSA signatures with SHA-1 (`ssh-rsa`).

RSA keys of any size keep working: every OpenSSH client since 7.2 (2016) signs them with SHA-2 (`rsa-sha2-256` or `rsa-sha2-512`). Only older clients, or libraries that always sign with SHA-1, are affected.

On all three endpoints:

- The servers offer the hybrid post-quantum key exchange `mlkem768x25519-sha256`. This is live since December 3, 2026.
- From [DATE TBD], you can add `ssh-mldsa44-ed25519` keys in your [SSH key settings](https://huggingface.co/settings/keys).
- DSA (`ssh-dss`) keys are no longer accepted.

<!-- TODO(Adrien): SHA-1 refusal on rotation day needs the gitlab-shell public_key_algorithms change (sent to the assistant) and workloads#5837 deployed. ML-DSA date = sshMldsaKeysEnabled. -->

Your Ed25519, ECDSA and RSA keys keep working.

## What you need to do

### On your machine

After the rotation, your next `git pull` or `git push` over SSH stops with:

```
WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!
```

Install the official keys first, then connect with strict checking:

```sh
# Remove the old hf.co entries from ~/.ssh/known_hosts
ssh-keygen -R hf.co

# Add the new entries, copied from this post or from the Hub documentation
cat >> ~/.ssh/known_hosts <<'EOF'
hf.co ssh-ed25519 [TBD]
hf.co ecdsa-sha2-nistp256 [TBD]
hf.co ssh-rsa [TBD]
hf.co ssh-mldsa44-ed25519 [TBD]
EOF

# Connect: SSH refuses any key that is not in known_hosts
ssh -o StrictHostKeyChecking=yes -T git@hf.co
```

If you use another `known_hosts` file, add `-f <file>` to `ssh-keygen -R`. If you connect through an alias in `~/.ssh/config`, or on a custom port, use the name that is in your `known_hosts` file.

If you prefer to accept the key when SSH asks, compare the key type and the full SHA256 fingerprint with the [list below](#new-host-key-fingerprints). If anything does not match, stop, and contact us at security@huggingface.co.

### In CI and automation

If you pin our host keys in CI, in a Docker image or in a deploy script:

1. **Before** the rotation, add the [new `known_hosts` lines](#known_hosts-lines) next to the old ones. SSH accepts a key if it matches any line, so your jobs keep working through the cutover.
2. **After** the rotation, remove the old lines. Note that `ssh-keygen -R hf.co` removes *all* `hf.co` lines, the new ones too: edit the file, or run it and add the new lines again.

Keep `StrictHostKeyChecking=yes` in CI, and make sure the pins are in the `known_hosts` file that your Git process reads. Do not use `ssh-keyscan` to fill it: its output is not authenticated.

Our servers do not support OpenSSH's `UpdateHostKeys` extension, so clients do not pick up the new keys on their own.

### If you still use a DSA key

Replace it with an Ed25519 key (`ssh-keygen -t ed25519`) and [add it to your account](https://huggingface.co/settings/keys).

## New host key fingerprints

From [DATE TBD] at [TIME TBD] UTC, `hf.co` presents these keys:

```
ED25519           SHA256:[TBD]
ECDSA             SHA256:[TBD]
RSA               SHA256:[TBD]
MLDSA44-ED25519   SHA256:[TBD]
```

<!-- TODO(Adrien): confirm the key types we keep (RSA? ECDSA?). Check each fingerprint against its known_hosts line before publishing. -->

Until then, it presents the current keys:

```
ED25519           SHA256:dVjzGIdV7d6cwKIeZiCoRMa2gMvSKfGZAvHf4gMiMao
ECDSA             SHA256:aBG5R7IomF4BSsx/h6tNAUVLhEkkaNGB8Sluyh/Q/qY
RSA               SHA256:uqjYymysBGCXXiMVebB8L8RIuWbPSKGBxQQNhcT5a3Q
```

To check the fingerprints of the `hf.co` entries in your `known_hosts` file:

```sh
ssh-keygen -l -F hf.co
```

### known_hosts lines

```
hf.co ssh-ed25519 [TBD]
hf.co ecdsa-sha2-nistp256 [TBD]
hf.co ssh-rsa [TBD]
hf.co ssh-mldsa44-ed25519 [TBD]
```

The `ssh-rsa` in the third line is the type of the public key, not the SHA-1 signature algorithm.

The same lines are in the [Git over SSH documentation](https://huggingface.co/docs/hub/security-git-ssh).

## Why post-quantum SSH, and why now

Until recently, the case for post-quantum cryptography was about the future: a large enough quantum computer could one day break the elliptic curves SSH relies on, and traffic recorded today could be decrypted then ("store now, decrypt later"). Most estimates put such a computer in the 2030s.

That timeline is no longer the only reason to move. On December 5, Anthropic and OpenAI [announced](https://www.anthropic.com/news/joint-statement-cryptography) that their researchers had found weaknesses in some of the cryptography the internet uses today, and that NIST's post-quantum standards "rely on different math principles that do not share the same weaknesses." Both companies are bringing their own migrations forward to the first half of 2027.

<!-- TODO(Adrien): add our own commitment here if we have one (e.g. Hub migration deadline). -->

For SSH, this means two things:

- **The key exchange protects your traffic.** `mlkem768x25519-sha256` combines ML-KEM-768 (NIST FIPS 203) with X25519. The connection stays secure as long as either one holds, so it is never weaker than what you use today. It is the default since OpenSSH 10.0, and OpenSSH 10.1 and later warn you when a connection does not use it.
- **Signatures prove who is on each end.** `ssh-mldsa44-ed25519` combines ML-DSA-44 (NIST FIPS 204) with Ed25519, and a signature is valid only if both parts verify. OpenSSH supports it from 10.6.

We are adding a post-quantum host key to `hf.co`, so we also rotate the others at the same time. This way, you update your `known_hosts` only once.

## Check your key exchange

```sh
ssh -v -S none -T git@hf.co 2>&1 | grep "kex: algorithm"
```

You should see `kex: algorithm: mlkem768x25519-sha256`. The `-S none` option forces a new connection, in case you reuse one with `ControlMaster`.

## Try a post-quantum key

<!-- TODO(Adrien): only once sshMldsaKeysEnabled is on (and workloads#5837 deployed for Spaces and Jobs). -->

You need OpenSSH 10.6 or later (check with `ssh -V`). Generate a key:

```sh
ssh-keygen -t mldsa44-ed25519 -C "your_email@example.com"
```

Add the content of `~/.ssh/id_mldsa44_ed25519.pub` in your [SSH key settings](https://huggingface.co/settings/keys). Then test it, with only this key:

```sh
ssh -v -S none -o IdentitiesOnly=yes -i ~/.ssh/id_mldsa44_ed25519 -T git@hf.co
```

Check that the output contains a `Server accepts key:` line with the path of this key, and that the greeting shows your username. The same key also works for `ssh.hf.space` and `ssh.hf.jobs`.

## FAQ

**Do I need to generate a new SSH key?**
No. The rotation only concerns the keys of our server. You need a new key only if you still use DSA.

**Do I have to use a post-quantum key?**
No, it is optional. Your traffic is protected against recorded-traffic attacks as soon as your client negotiates the post-quantum key exchange, whatever key type you use.

**I see "REMOTE HOST IDENTIFICATION HAS CHANGED". Is it an attack?**
Before the rotation, treat it as one: do not connect. After the rotation, install the new keys as shown above. If a fingerprint does not match, contact security@huggingface.co.

**Does this affect HTTPS or tokens?**
No. Only SSH is affected.

## For our community

If you see a fingerprint that does not match this post, contact us at security@huggingface.co. For setup questions, open a thread on the [forum](https://discuss.huggingface.co/). Thanks for helping us keep the Hub secure!
