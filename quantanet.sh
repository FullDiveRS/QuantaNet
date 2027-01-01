#!/usr/bin/env bash
# Convenience wrapper: runs the QuantaNet CLI as `quantanet`.
# Usage: ./quantanet.sh <command> ...   (or: dotnet run --project src/QuantaNet.Cli -- <command>)
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec dotnet "$DIR/src/QuantaNet.Cli/bin/Release/net8.0/QuantaNet.Cli.dll" "$@"
