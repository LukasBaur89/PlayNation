import urllib.request, urllib.parse, xml.etree.ElementTree as ET, sys
base = 'http://download.opencontent.netflix.com.s3.amazonaws.com/'
def ls(prefix, maxk=1000):
    url = base + '?list-type=2&prefix=' + urllib.parse.quote(prefix) + '&max-keys=%d' % maxk
    req = urllib.request.Request(url, headers={'User-Agent': 'curl/8'})
    with urllib.request.urlopen(req, timeout=60) as r:
        root = ET.fromstring(r.read())
    ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    items = []
    for c in root.findall('.//s3:Contents', ns):
        k = c.find('s3:Key', ns).text; sz = int(c.find('s3:Size', ns).text)
        items.append((k, sz))
    trunc = root.find('s3:IsTruncated', ns)
    return items, (trunc is not None and trunc.text == 'true')
for prefix in sys.argv[1:]:
    items, trunc = ls(prefix)
    print('=== prefix', prefix, 'n', len(items), 'trunc', trunc, 'totalGB', round(sum(s for _, s in items) / 1e9, 2))
    for k, s in sorted(items, key=lambda x: -x[1])[:30]:
        print('  %8.1f MB  %s' % (s / 1e6, k))
