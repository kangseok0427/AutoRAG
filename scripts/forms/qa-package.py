import argparse, os, shutil, subprocess, zipfile
from pathlib import Path
P=argparse.ArgumentParser()
P.add_argument('platform',choices=['Windows-x64','macOS-arm64','Linux-x64'])
P.add_argument('output',type=Path)
a=P.parse_args()
root=Path.cwd()
sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
base="0d0bc519093297e6e5f453921f47d0a58b20dd50"
patch=subprocess.check_output(['git','diff',base,sha,'--','src','scripts/forms','docs/reference/form-check.md','test/forms'])
launchers={
'Windows-x64':('START-Windows.cmd','@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0"\r\nwhere py >nul 2>nul\r\nif errorlevel 1 goto python\r\npy -3 scripts\\forms\\start.py %*\r\ngoto done\r\n:python\r\npython scripts\\forms\\start.py %*\r\n:done\r\nset "rc=%errorlevel%"\r\nif "%~1"=="" pause\r\nexit /b %rc%\r\n'),
'macOS-arm64':('START-Mac.command','#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nexec python3 scripts/forms/start.py "$@"\n'),
'Linux-x64':('start-linux.sh','#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nexec python3 scripts/forms/start.py "$@"\n')}
launcher,body=launchers[a.platform]
cmd=launcher if a.platform.startswith('Windows') else 'sh '+launcher
readme=f"""# AutoRAG 제출 전 양식 점검 · {a.platform}

기준 AutoRAG {base[:8]} / 개선판 {sha[:8]}. 이 묶음에는 빌드한 전체 AutoRAG CLI, 수정 소스, 테스트, 변경 패치와 데모가 들어 있습니다.

## 시작

Node.js 24 이상(npm 포함), Python 3.9 이상, 최초 1회 인터넷 연결이 필요합니다. 압축을 완전히 해제한 후 터미널에서 이 폴더로 이동해 `{cmd}`를 실행하세요. macOS는 터미널 실행을 권장합니다. Windows PowerShell에서는 `.\\{launcher}`를 사용하세요. 이 안내의 Windows 명령은 Windows 패키지에서만 사용합니다.

첫 실행에 패키지 의존성을 설치합니다. Bun이 없으면 로컬에 설치합니다. MinSync 0.7.9가 PATH에 없으면 OS에 맞는 공식 릴리스의 SHA-256을 검증해 이 폴더 안에 설치합니다. API 키와 유료 모델은 사용하지 않습니다.

## 데모와 내 서류

기본 실행은 새 `runs/form-run-*/` 디렉터리에 더미 문서를 만들고 등록, 공란·누락 판정, 수정, 양식 변경, 동일 사본을 순차 검증합니다. 입력과 `evidence.json`을 남깁니다. 종료 화면의 initial은 첫 판정이며, 마지막 단계까지 문서를 수정하므로 종료 후 제출본 내용과 다릅니다.

실제 작업은 아래 명령을 같은 폴더에서 실행하세요. 예시는 해제한 폴더 바로 아래의 `documents` 안에 두 입력 파일을 둔 경우입니다. PowerShell에서는 명령 앞에 `.\\`를 붙이세요.

    {cmd} cli form register documents/official.md documents/submission.md --workspace workspace --search-paths documents
    {cmd} cli refresh --method parsed --workspace workspace --search-paths documents
    {cmd} cli form check documents/submission.md --workspace workspace --search-paths documents

필수 라인은 `팀장 성명 (필수):` 형식입니다. `## 작성 예시` 구역의 값은 배제합니다. `## 실제 작성란`을 같은 단계 제목으로 넣으세요. Markdown 표·PDF·DOCX는 이 버전 양식 점검 대상에 포함하지 않습니다. 공란은 제출본, 삭제 항목은 양식의 실제 줄을 표시합니다. 종료 코드 0은 기입 완료, 3은 확인할 항목 있음, 1은 점검 결과 사용 불가입니다. 문서 수정 후 refresh를 다시 실행하세요.

## 수치와 변경점

`{cmd} bench 9 67`은 문서 67개·양식 1쌍으로 최초·무변경·한 칸 수정의 parsed refresh를 각각 9쌍 비교합니다. 켬/끔 순서를 교대하고 예열 1쌍을 제외합니다. 출력값은 ms입니다. CLI 시작 시간은 해당 API 벤치마크에서 제외합니다.

- src/forms/review.ts — 필수·선택, 예시 구간, 빈 값, 사라진 항목과 근거 줄 판정
- src/forms/store.ts — 양식 등록, 캐시 재사용, 변경 감지, 동일 사본 처리
- src/mirror/sync.ts — parsed refresh 직후 등록한 문서만 점검
- src/cli/commands/form.ts, src/cli/index.ts, src/cli/command-help.ts — register/check 명령과 JSON·텍스트 출력
- src/agent/search-documents.ts — 점검 불가 진단 코드
- changes.patch — 기준판에서 변경된 소스 전체
"""
files=subprocess.check_output(['git','ls-files','-z']).decode().strip('\0').split('\0')
dirs=('src/','scripts/','skills/','internal-skills/','vendor/','licenses/','test/forms/')
roots={'package.json','bun.lock','tsconfig.json','tsconfig.build.json','biome.json','vitest.config.ts','LICENSE','NOTICE','README.md','docs/reference/form-check.md'}
a.output.mkdir(parents=True,exist_ok=True)
out=a.output/f'AutoRAG-FormCheck-{a.platform}.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for f in files:
        if f.startswith(dirs) or f in roots:z.write(root/f,f)
    for path in sorted((root/'dist').rglob('*')):
        if path.is_file():z.write(path,path.relative_to(root))
    z.writestr('START-HERE.md',readme)
    z.writestr('changes.patch',patch)
    info=zipfile.ZipInfo(launcher);info.create_system=3;info.external_attr=0o100755<<16
    z.writestr(info,body)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    assert 'dist/cli/index.js' in z.namelist()
print(out.resolve())
