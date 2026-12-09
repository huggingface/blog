---
title: "Post-quantum SSH on the Hub"
thumbnail: /blog/assets/ssh-post-quantum/thumbnail.png
authors:
- user: XciD
---

# Post-quantum SSH on the Hub

> **Edit (December 9, 2026):** with OpenSSH older than 10.6, do not add the `ssh-mldsa44-ed25519` lines to your `known_hosts` file: `ssh-keygen -R` and `ssh-keygen -H` then refuse the whole file, for every host. We updated the [commands below](#on-your-machine) to skip these lines on older clients. If you already added them, remove them from your `known_hosts` file. Thanks to the reader who reported it!


On **Wednesday, December 9, 2026 at 09:00 UTC**, we will rotate the SSH host keys of `hf.co` (Git over SSH), `ssh.hf.space` (Spaces) and `ssh.hf.jobs` (Jobs). Each new set includes a post-quantum host key. You can optionally use post-quantum SSH keys on your account.

## Who is affected

You are affected if you connect to the Hub over SSH, on your machine or in CI:

- with Git: run `git remote -v` in your repository. If the remote starts with `git@hf.co:`, read on. If it starts with `https://huggingface.co/`, nothing changes for you;
- to a Space or a Job, with `ssh` or with `hf spaces ssh` and `hf jobs ssh`.

Tokens and HTTPS access are not affected.

## What changes

On December 9, 2026 at 09:00 UTC:

- the host keys of `hf.co`, `ssh.hf.space` and `ssh.hf.jobs` change;
- `hf.co`, `ssh.hf.space` and `ssh.hf.jobs` refuse RSA signatures with SHA-1 (`ssh-rsa`).

RSA keys of any size keep working: every OpenSSH client since 7.2 (2016) signs them with SHA-2 (`rsa-sha2-256` or `rsa-sha2-512`). Only older clients, or libraries that always sign with SHA-1, are affected.

On all three endpoints:

- The servers offer the hybrid post-quantum key exchange `mlkem768x25519-sha256`. This is live since December 3, 2026.
- Since December 7, 2026, you can add `ssh-mldsa44-ed25519` keys in your [SSH key settings](https://huggingface.co/settings/keys).
- DSA (`ssh-dss`) keys are no longer accepted.

Your Ed25519, ECDSA and RSA keys keep working.

## What you need to do

### On your machine

After the rotation, your next `git pull` or `git push` over SSH, or your next SSH connection to a Space or a Job, will stop with:

```
WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!
```

Install the official keys first, then connect with strict checking:

```sh
# Remove the old entries from ~/.ssh/known_hosts
ssh-keygen -R hf.co
ssh-keygen -R ssh.hf.space
ssh-keygen -R ssh.hf.jobs

# Add the new entries, copied from the "known_hosts lines" section below.
# Clients older than OpenSSH 10.6 do not know ssh-mldsa44-ed25519: skip those lines.
if ssh -Q key | grep -qx ssh-mldsa44-ed25519; then
  cat >> ~/.ssh/known_hosts
else
  grep -v ssh-mldsa44-ed25519 >> ~/.ssh/known_hosts
fi <<'EOF'
<paste the lines here>
EOF

# Connect: SSH refuses any key that is not in known_hosts
ssh -o StrictHostKeyChecking=yes -T git@hf.co
```

If you use another `known_hosts` file, add `-f <file>` to `ssh-keygen -R`. If you connect through an alias in `~/.ssh/config`, or on a custom port, use the name that is in your `known_hosts` file.

If you prefer to accept the key when SSH asks, compare the key type and the full SHA256 fingerprint with the [list below](#new-host-key-fingerprints). If anything does not match, stop, and contact us at security@huggingface.co.

### In CI and automation

If you pin our host keys in CI, in a Docker image or in a deploy script:

1. **Before** the rotation, add the [new `known_hosts` lines](#known_hosts-lines) next to the old ones. SSH accepts a key if it matches any line, so your jobs keep working through the cutover.
2. **After** the rotation, remove the old lines. Note that `ssh-keygen -R <host>` removes *all* the lines of that host, the new ones too: edit the file, or run it and add the new lines again.

During the cutover, which takes a few minutes, a connection can still reach a server with the old keys. With both sets in your file, it works either way.

Keep `StrictHostKeyChecking=yes` in CI, and make sure the pins are in the `known_hosts` file that your Git process reads. If your CI image runs OpenSSH older than 10.6 (for example Ubuntu 24.04 or Debian 12), leave out the `ssh-mldsa44-ed25519` lines, as explained [below](#known_hosts-lines). Do not use `ssh-keyscan` to fill it: its output is not authenticated.

Our servers do not support OpenSSH's `UpdateHostKeys` extension, so clients do not pick up the new keys on their own.

### If you still use a DSA key

Replace it with an Ed25519 key (`ssh-keygen -t ed25519`) and [add it to your account](https://huggingface.co/settings/keys).

## New host key fingerprints

From December 9, 2026 at 09:00 UTC, our servers will present these keys.

`hf.co`:

```
ED25519           SHA256:dbt2eFXulrxTk9MqjCF0R7u389eHU31jtukZ0H0S9XA
ECDSA             SHA256:OLPPfgCLE0YHfCAibysvBRBrrHuY41Rn5ioaaYxpu2Q
RSA               SHA256:Lr8HviRpbPoK+9BBl617fr3g8ZwBAEqgyFvVM3IxzkM
MLDSA44-ED25519   SHA256:aFj2Bc9LTzUCvve365QR4mhIuEwJ+hN0SFirsgvPPAw
```

`ssh.hf.space`:

```
ED25519           SHA256:smPx/JsoCaURTEX2lTcqkQhj53UUhglLtd5x7vBsdMI
MLDSA44-ED25519   SHA256:ayeTzFcpS8uCRxx5+udanLxMf7Hv3WgH1MdJeKdgfAc
```

`ssh.hf.jobs`:

```
ED25519           SHA256:63p4RKJiW4Xb3ztGI2SwdcErn8TeZWHcsMikmQwPq1k
MLDSA44-ED25519   SHA256:2XcMcCpwufVp38Xh8J9IuH6RO1vc7gCjF4orqpvyTLc
```

Until then, they present the current keys:

```
hf.co          ED25519           SHA256:dVjzGIdV7d6cwKIeZiCoRMa2gMvSKfGZAvHf4gMiMao
hf.co          ECDSA             SHA256:aBG5R7IomF4BSsx/h6tNAUVLhEkkaNGB8Sluyh/Q/qY
hf.co          RSA               SHA256:uqjYymysBGCXXiMVebB8L8RIuWbPSKGBxQQNhcT5a3Q
hf.co          MLDSA44-ED25519   SHA256:IL0b936CC6dYQ6cNwcdrLtIz0p0keo2oo/1MsZDKswk
ssh.hf.space   ED25519           SHA256:hDOLEkms3mtv/Nkk1Nanj2qb1aHuOJWWE1nv1DfIZ5I
ssh.hf.space   MLDSA44-ED25519   SHA256:aadkIxUh1Y8ZgfAswl9fM9eQGM6ghDEiggnXedFbjmA
ssh.hf.jobs    ED25519           SHA256:+b69EmerC8mh2apqi2A5fJMuyoIDhfIMUFiRpigZSyg
ssh.hf.jobs    MLDSA44-ED25519   SHA256:u1huMl/45OkgT7OX6TjdhcWgKT387k47hl7KyXc7MNA
```

To check the fingerprints of the entries in your `known_hosts` file:

```sh
ssh-keygen -l -F hf.co
```

### known_hosts lines

```
hf.co ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGNYgm/8BnQtYUvEuKYVv0k7zbhdJO7P+EdZMOlMqVVb
hf.co ecdsa-sha2-nistp256 AAAAE2VjZHNhLXNoYTItbmlzdHAyNTYAAAAIbmlzdHAyNTYAAABBBIOTmDkOLWHOIH2nB1qUxbTJPl2doeJggbpF5XKz3G+5XYXC+5iMKAnJDPTaqNZnVq7ErjssZPhl16Xbv4B/QMw=
hf.co ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABgQDPuuzMyquz4wVXYbgJeWfiwM/wxksF0fjvcm1iFPBZLMuHXkOFScEz7OYdXxWYu8k3Pe33xJdxLlm6u4ZrqGB5VoW3M8o97fsnTpEiRKpRIafvA7vDRgi4xy/67pUcFJKopm3MgNOLKbIzEW8F+swls/AhK4PYlVhvSRa7F/ZaqioVfgcWdV4+roMP86ldG6TNx8t2Z3KbeQfCIc8Nn1x7o3nLsa0wppNTTcdRQ9dBBufOWyQ1VqoZTu1iRD5FZBy/G0+HmTqBJbAKsTwJagCloBdP4glf8lnRdQBWTK30HD1O2V52WCtSqlBiA6xtlc7somP7ytnYapyh6z7wvM5QBC/7PMnnv5Bm4ENKXjPNOKitSjhj1v4I121Kd2jt2KFgHx/Tm80TJKZrut6VUlFhEJlFdj1cv89Tqr8zAgEnpPI9Q7I8S+q+uvG6sD6yxZ1RJW0wrngE0/xVYys7VtYhqwLUwdsO458OvIkNTjmyF7zQ4RXSWw6vN/aXGiGVNX8=
hf.co ssh-mldsa44-ed25519 AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVA2xOEEJMkk3/0wcFK3gTd3iooLR0i7zDam1mFGOnf+s9/SN92OJHEpaEdYG5htXhZrI6A9eogJKDjd/7VmASuSPhZaDSdr+doXHn3/26STRgzn71AFtRfWNhZdlhfFuH+8ZXgpjG4WJro2NHmDZGIXG03IFT+NPVLUJcEiCsgp+wBOf2IifSMZ9LhtSAdYHhIfb3vGfUcjh8fvJrB1I3rojW/N+yYKitwd3rvn5EpkzXK2ANPb4QO99kBRnwR6+W9WGEYWxyhyorGq3BIs4OO1q1fR0hhOaSPlDaluI+wADhBZiHx15R2Pc52Tkvwa5ViXn4Q2hZJmdr6l42JRNE3YC3Ww7rGzyjfBzMddBNNha0KvOIb9lnN3KLDwJWDMAklP8BA8yU9o97VuLJusCm6KknGx9LgHvD0C6yUCMb+IfJLbvvVnLn1ZE96M01gfk85x1FRlc/C97wWK/yx/cKxBaehvKVz93o02nlG5/IXd3FY8xcOtX6eJm/OQEA0VidJZ29eVOdEWuLqcS8oo083PdRCh9QfPwat68qLaA+lVxKu2ycr5GzLXaHgvN+/WUVhwhbXQlSHHl2oAEJcX/FCsGmeyr0Cj8XoNK1wu64mFFPPsbUQXJ3Ave1EJUu/PXXHdosOF/XVVgeIzgxnERYP6CNt/BAfc94+aDPRb6CnpWghUfndmR3gxPiYgeVfVGTlYctyhd1dRRaEMMEEx6O+LxjERat8k2VbU+Msm6W5jvwBVUbXkqiygXMMiEb0myzKxi+8so+Dfg7RYIJPksT6BCtA7ySUPU27ujs2UYNnJxNHaHFwBfgn2C+mmZNGRjVm58hxbZdx/zYiwCq+a6fxx2Emx+nTyC8BPZlcn2GAj9mYfrECdXykqSxVp1hgp4vP49shLCi5kuFmI69TmamTIZaBfl54+7qAzy+udl3y+f7X+rYv8IWjX/HE3V4rnsvDH/gf5oYW6Tu/g8Qspv6OIGvAyh2NM6LZaY7bEyBC6TUu0PqUCC9mrB6qry6ukIMKW4S4Tf5FJQiAmnhb82h22q4mgW7pKL2q2jscWFcQQeE4ZMnde1LOLmqrjvSmvfJovmXL9DLe1717ORZIE1E6Wf5Jf6XdUPscDGIKi/CCW5CoAU2AMRmxsqrF4YJK4Rr9N2UYBqloD03alH0JosfkfvQY4teHxEoboCftW56bf0wkjRdEEePHa0qxKRukzkoLX/z6qTPXkMf+fuNspbMezrY4hFJpw/j0YBmBIkTqnWeAfhA/vVxNbgzBTHTcVOodNCEzMfRjqyS0oDeUImVpHhxIrHNV46mWIJEKN98ptL+t2ayXysvyFXJTAUckaPdNbdwuCwpozeWSIJvXYrpxRQY492gqfye6bhClH8DxJHAOHSekYSzWoYMPbKIwUUV1pqQMxNnDK/YrlToA4rfJyaWDmYh7S6eNj/WOFHXnE1r4brITkEvbmu4lMvnH0mu2KFMFn0w+FsHfeSJLe8OBp+er/cYBK2ypO/Qx4oi6tyYmP1e+htFmnKCg/k4hZZDl7CYyUacIkgNkIvj99PzMvQo0ZssicQu+qE/yCuGeP2y/6FkbUkCBh6uQs3Q2JMosZyFbpqMrrkjnxRRQRS1k3oJ2L7RcKfHscpMhp9ySeGuavGE5PpCjbboeWwKFmxsQzRhXBM1RM5LDvHUhqFLFR+9eb1zgmZAifWRnHisq72SQRMGacMmurq+kDxb519EdYpLNSg/3eMw9xwzkMxb40QTCSoehhuJ3QoJSTsnuv3efLQC6CNDxNUGXMQnaKCBH
ssh.hf.space ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGwmvPbK2/kpwJIkTklkPRVbyNVLYQ9xaWkzft8Ev2/F
ssh.hf.space ssh-mldsa44-ed25519 AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVAFYfm8ne/BEMWOVWONvAFyXhkz0YQwVAHQLhssjY7719+uonuofO2bnnsED6O/F/45c0b5UmLcRpKL/5Vh6aLnfXlZz3hdkRnSrEqqzqn/RP/GK+r5FC3DHuK8Yln2bmYpfmLL1TjtrF1kkvO+Zr3opNUMO+tjvPbkuZVQDlJVrYTZb5I7Ctg5RzEMK69et8BJmf/p5Fo5IPJohoqmzjVpq1EtnR9X9fR2ZzdODphNS255Ioat1sSdLiTOw0SVzAbIEPduHCJhmHCgBBdU9Oh9I6qIOUFOJuRf7h4CLCRor3kK+a+NzsD1XpZ3m71G7Mtjh8XmDVGiUnQNTHNkZ25D0WiUk5i8ca/Hgo36VUcSMyXy/9bcumeQjmuyX8/1fgwOCqrd0SYOc3JBPDDvUSWScQA/Bh+tb0NJ6isPQf/MBJyIK6JBfGr64lIhlRFoYQ0qpZ+n1IuYaMkCOY7u1CaUmr/6BR38n9aQiENSWoS9B5JTuHHAQ7tDFN8+n3d1N+MwS8OaHbbSuSTEi19f6ktpea+DNj3gvmSIpMMyFfx+VPxOBJrxZKtwQamUV+6HaV5s0uoUPkcI4jJ/Qwhf5XfHIRNFtsVs5XJnHeKE/VSHjA1sLorvbKB0gaK0bduccagRgsEGbMuwOF+AP4wmaZMpb8dqOlBlVYGYgYlr/RzQitJfa2BQmLKiO8A/1djsrq+p09/sVHJzICw0pTPekzPvo2L4Lu54UlhjZ02nXUIeFZfzQ3GdcTD0GgrLcTMztYWuEju1/hX5xrYuUMIjiJnYe2Zwf8Nnr0OhvzdrS5pfpJ8rnEutG1/DwrLc46cb8dgNXVfi7K9sTP0+Z7mO6L6gcFSeMF66Ume/9WAie2zM54m+k1L/vRzo1jJ+8DwreBrAoS8bELZkZM3fznVQ5u9jTLvdtK3eROmlCG2Z0SffyubEoPxzqG7xq+0zoYq4Wg6f5EC7qKPn9fqnY7THZc5Ch4lpjdZAkzWV20yMdWXnkHY5zCDR2rDJLndV3TkM3xM/yofg1MnBjLM+owjR5AcxpuTtoZERTQVQVKpK9bw3cE1z9E/VKJcOQqRahCuJZ3qqMP9UepFpHnOmfBqLi2/YMKQ0mxZADR0bvP6KtbV01/XSDEDlM+cXmfH3/Mco5OoyB7LVFmAdEtPmOFdRK9O2au1BS4canSqUXySHMCX16DI76BDt4J8hMXgWIvd98zEjGdnhzKVDc1H67VYgUeLI8rzJh87uUnv3gyGEDhcEoBjRf4Ps+G44M5EMusEAlA6v3c5a9gLNzcfaugWBB/g6WRwD/TV9xst8As5mOWn+/mcgflNARTVN+Q+439apdy3wuzWvcQPiv1jtWfYKOTAcNgVkYdP0Q/nsmS+ANHMCsXUFZaD48aYMjx8neiq+X2TiDoUMuy40PBbdHvhBX3dhjwPiaUcGboT33c+/LUrYZTNILPF06aXUdqNP5jBNnWx6ozNO/KWriUQHrlUAjsj1pfcIJUbIr/ZbYctewxx4e0+BEnv2rvO66IZ0b+eI+51BT3VDiOwuBioUl601Aq+dFaMxmhDesZ9XOZDT0BgXMSHlcJ9nCrBgOXXTlDsf1Nrf+kLUHiov5IvZI8MjIk51xZZwwDs+aA5Cl54WfVNMC1aUZnA8zcI76OFFMfuS1F6r/G+DtpYW33Zi8gf6DXHPPt+yiD9cRJqUgYJ5deeNXEaY1k4frujfB2rOPHmvHnx8YcgiHfGpb5C7mg5ENNoj9LZrfcq4c1IU3OnHoAxZCHCsqy6cTysmy2JY5apx/pU
ssh.hf.jobs ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIDEjB+RXNBeumnwUxWByi8U+MpVKC0CoYPkDhO8HxDZB
ssh.hf.jobs ssh-mldsa44-ed25519 AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVAXZD9Pc3wUos1HIi6v2gKXtnd1Sq24r4qt67YEin0qn8A9lpVJRVOfPBoibmBUcXHYSl0iRF/qS8Xmh/t/knWl5Wwx5Giq+NiskLbLU6+1oHcuUfGWKb70Bwvb8SbDoWRVjswrQ8n4sjdmlIBJwYY8gkgjqxP0VCjkl41+4fBhLDTgv9126/G8Vu9Tsna1xe5cq79td9vnFOGA+sdWkg3WoCC2qhROaxxp928Bf/WQ0YErEVtoTXnUlcdqiUqRQw6vCySH88UYGsMwdLxW9Ll4BbC3W/U72gxoMaEsW+AzB6zXGDKaRZY2m0IetYt0QhqA5VdqNImCGGbrY2j5g6HIm6M0hg9BQwVVdYyKCf8Y41K+vo9piW4rySO1bc0rzGTYkLOxG661cx+oT1ppSpxe8uSFWjXP9E6A9ZAgy5Gu0F7EQ3WIkIxXANUlVo5nkLDo5gLYvkFQr+OSbH9CFRfL2CUnQDX55FkqknHS39mTAKhtsJDHKqLPDKfX1Q48u+e8ftbOUlcWuHJrOzAG4c0QETkRuRLt/u7K6MQiGVPiIGG7nM5ljLOCf5tQ7C+owNlrn6D5jFIza89eC13u6PO4uQqCC0qdZVqr/N5lcIOw3XtaMyNCLzlpwtqQ6svv3WSojnqU+6vQhfgtUTYyKEdu9zTNDcnQpLpM2Z7K97hbr2QeibLQnokkgpQovM+FEdNgxfHSiAhbQpc5Ns2Omc0EgrXACNlnVt6HiDEAphjvo2Edx5FY5DP2Ng47MPIO1R+PTsfEP3+fIe8MxlGI28GlAU11OZpmgaGwdN53rwDF9IXmCORykFanU3RfLoffsWFu+Tt2f6daHbjsLbQddbS1Z0Y7Wl1Xhh9l4X985K3ceyba7KskDA4+aZG0I4TBszoQN8Kzq6RROPu1My9KY8VKQSXm1gs6OJ70eALm4+mwzhnvYLK8pxcJ7FTZrQNJ8jqB2sSIBJibJ/380yVY5dCft501HuTIc1/7gtXKylRyVCl6AWODfkIkA4xvQ07Sv16oF/wCu69N+iIfJOTQGQ7EWKRAKWbbQpcYpFm5Exa+Etf6z8DKfrzS95YfqkZzxV2mQIAVBF1EnRi7KlsAoISpWinqaadegaA5ZGDaUoCHGLUkVsBaIQrZu0tGGTO4oOqO1TDn0BDxSWTyKTYsMnpPLfBxL3V8OPkHoTo+EPdsaJOq6mVspZ8eaFjGVMULGz2CC8LR1ofRvd8Rkazb4WMgeemX477yQ/od+b8IjhkbfafOLqocoaJGQJg40c8G3lhO0uLwTa/vOZnR76uBoMKKjo/urladKiQljYzvjJ6Xynbl4IPbzXbB/j9X3n7n3tMjTpRPmPxftJqY76uQVtQ9kDgYuNF7NEkylOq/X9JKrUc4C/m8RgqzSIdeGVenbObHG6cCID/liOs9rTeaGlWc3iTE467/Qj+2A0jyByg8lUhpuvt0Li51o5MiV45mA/uwYQt6X4U6sDxdyLHrpsTgxDYMY9Ef05oieXlkFFcaFMJsRlDAA16BLMCfjA/vg9uw2zfYDYgOffLoo7ekssL6wCLZAPkjCjyLnTApsiQ8pErgCI2Sqi/IwV0Vsz0ZFgROHIrrhTPfk9cD2fBb/iT5EfA8yQ9sTY5GvJsUMuW3zK81apEnHcRjmZgvSCLtfX2wTbYudjkR1zjFCCqm2Cbd674/lV5FuvKzjSeSLtLIr/UF1f5n9WpkgO5fVZKdIl9gZGl/ZBXGDCQsU6mWuwinsyEp62uOGrXblICfC3yXrjOBQztZ4IUtLyp1ZC7jmWd
```

The `ssh-rsa` in the `hf.co` lines is the type of the public key, not the SHA-1 signature algorithm.

> [!WARNING]
> Add the `ssh-mldsa44-ed25519` lines only if your client supports them: `ssh -Q key | grep -x ssh-mldsa44-ed25519` prints the type with OpenSSH 10.6 or later. Older clients can still connect with these lines in the file, but `ssh-keygen -R` and `ssh-keygen -H` then refuse the whole file and leave it unchanged, for every host. If this already happened, remove the `ssh-mldsa44-ed25519` lines from your `known_hosts` file.

## Why post-quantum SSH, and why now

Until recently, the case for post-quantum cryptography (also called post-AI cryptography [by some](https://x.com/julien_c/status/2128449062991221201)) was about the future: a large enough quantum computer could one day break the elliptic curves SSH relies on, and traffic recorded today could be decrypted then ("store now, decrypt later"). Most estimates put such a computer in the 2030s.

That timeline is no longer the only reason to move. On December 5, Anthropic and OpenAI [announced](https://www.anthropic.com/news/joint-statement-cryptography) that their researchers had found weaknesses in some of the cryptography the internet uses today, and that NIST's post-quantum standards "rely on different math principles that do not share the same weaknesses." Both companies are bringing their own migrations forward to the first half of 2027.

For SSH, this means two things:

- **The key exchange protects your traffic.** `mlkem768x25519-sha256` combines ML-KEM-768 (NIST FIPS 203) with X25519. The connection stays secure as long as either one holds, so it is never weaker than what you use today. It is the default since OpenSSH 10.0, and OpenSSH 10.1 and later warn you when a connection does not use it.
- **Signatures prove who is on each end.** `ssh-mldsa44-ed25519` combines ML-DSA-44 (NIST FIPS 204) with Ed25519, and a signature is valid only if both parts verify. OpenSSH supports it from 10.6.

We are rotating all the host keys of `hf.co`, `ssh.hf.space` and `ssh.hf.jobs` at once, post-quantum keys included, so that you update your `known_hosts` only once.

## Check your key exchange

```sh
ssh -v -S none -T git@hf.co 2>&1 | grep "kex: algorithm"
```

You should see `kex: algorithm: mlkem768x25519-sha256`. The `-S none` option forces a new connection, in case you reuse one with `ControlMaster`.

## Try a post-quantum key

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
Before December 9 at 09:00 UTC, treat it as one: do not connect. After that, install the new keys as shown above. If a fingerprint does not match, contact security@huggingface.co.

**Does this affect HTTPS or tokens?**
No. Only SSH is affected.

## For our community

If you see a fingerprint that does not match this post, contact us at security@huggingface.co. For setup questions, open a thread on the [forum](https://discuss.huggingface.co/). Thanks for helping us keep the Hub secure!
