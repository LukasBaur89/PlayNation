import zipfile, collections, json, re, os
z = zipfile.ZipFile(r'D:\a64tmp\LIVE_HDR_MP4.zip')
infos = [i for i in z.infolist() if not i.filename.startswith('__MACOSX') and not i.is_dir()]
for i in infos:
    if not i.filename.endswith('.mp4'):
        print('=== NONMP4', i.filename, i.file_size)
        d = z.read(i)
        try: print(d.decode('utf-8', 'replace')[:2500])
        except Exception as e: print('bin', len(d))
mp4 = [i for i in infos if i.filename.endswith('.mp4')]
print('mp4 count', len(mp4), 'uncompressed GB', round(sum(i.file_size for i in mp4) / 1e9, 2))
# parse res_bitrate_content
rows = []
for i in mp4:
    fn = i.filename.split('/')[-1][:-4]
    parts = fn.split('_')
    if len(parts) >= 3:
        rows.append((parts[0], parts[1], '_'.join(parts[2:]), i.file_size, i.compress_size))
    else:
        rows.append(('?', fn, fn, i.file_size, i.compress_size))
print('res', collections.Counter(r[0] for r in rows)); print('bitrate', collections.Counter(r[1] for r in rows).most_common(15))
contents = sorted(set(r[2] for r in rows)); print('contents', len(contents), contents)
# per content list of variants (res,br,size)
byc = collections.defaultdict(list)
for r in rows: byc[r[2]].append(r)
for c in contents[:8]:
    print('---', c)
    for r in sorted(byc[c], key=lambda x: -x[3]): print('   %-6s %-7s %8.1f MB (zip %5.1f MB)' % (r[0], r[1], r[3] / 1e6, r[4] / 1e6))
print('sizes 4k_ref / 4k_15M / 4k_6M total MB', {k: round(sum(r[3] for r in rows if r[1] == k) / 1e6, 1) for k in ('ref', '15M', '6M', '9M', '3M')})
print('largest files:'); 
for r in sorted(rows, key=lambda x: -x[3])[:25]: print('  %-6s %-4s %-28s %7.1f MB' % (r[0], r[1], r[2], r[3] / 1e6))
json.dump([{'res': r[0], 'br': r[1], 'content': r[2], 'size': r[3], 'zipsize': r[4]} for r in rows], open(r'E:\pxplay\work\out\a64\livehdr_zip_inventory_raw.json', 'w'), indent=1)
