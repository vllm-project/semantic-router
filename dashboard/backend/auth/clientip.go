package auth

import (
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"strings"
)

// TrustedProxies are the peers whose X-Forwarded-For the dashboard believes.
// Without any, the client address is the connection's peer.
type TrustedProxies struct {
	all      bool
	prefixes []netip.Prefix
}

var privateProxyPrefixes = []string{
	"127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16",
	"::1/128", "fc00::/7", "fe80::/10",
}

// ParseTrustedProxies reads a comma-separated list of CIDRs or addresses,
// "private" for the loopback, private, shared and link-local ranges, or "all"
// for a peer that is always the one proxy in front.
func ParseTrustedProxies(raw string) (TrustedProxies, error) {
	var proxies TrustedProxies
	for _, item := range strings.Split(raw, ",") {
		item = strings.TrimSpace(item)
		switch strings.ToLower(item) {
		case "":
			continue
		case "all", "*":
			proxies.all = true
			continue
		case "private":
			for _, cidr := range privateProxyPrefixes {
				proxies.prefixes = append(proxies.prefixes, netip.MustParsePrefix(cidr))
			}
			continue
		}
		if prefix, err := netip.ParsePrefix(item); err == nil {
			proxies.prefixes = append(proxies.prefixes, prefix.Masked())
			continue
		}
		addr, err := netip.ParseAddr(item)
		if err != nil {
			return TrustedProxies{}, fmt.Errorf("trusted proxy %q is not an address, a CIDR, private or all", item)
		}
		proxies.prefixes = append(proxies.prefixes, netip.PrefixFrom(addr, addr.BitLen()))
	}
	return proxies, nil
}

// Configured reports whether any peer is trusted to name the client.
func (p TrustedProxies) Configured() bool {
	return p.all || len(p.prefixes) > 0
}

func (p TrustedProxies) trusts(addr netip.Addr) bool {
	if p.all {
		return true
	}
	addr = addr.Unmap()
	for _, prefix := range p.prefixes {
		if prefix.Contains(addr) {
			return true
		}
	}
	return false
}

// ClientAddr is the request's client: the connection's peer, or, while the
// peer is a trusted proxy, the nearest X-Forwarded-For entry that is not one.
// With "all" only the last entry, the one the peer itself added, names the
// client: every entry before it is the client's own to write.
func (p TrustedProxies) ClientAddr(r *http.Request) (netip.Addr, bool) {
	peer, ok := parseHostAddr(r.RemoteAddr)
	if !ok {
		return netip.Addr{}, false
	}
	if !p.trusts(peer) {
		return peer, true
	}
	hops := strings.Split(strings.Join(r.Header.Values("X-Forwarded-For"), ","), ",")
	if p.all {
		if last, ok := parseHostAddr(strings.TrimSpace(hops[len(hops)-1])); ok {
			return last, true
		}
		return peer, true
	}
	for index := len(hops) - 1; index >= 0; index-- {
		hop, ok := parseHostAddr(strings.TrimSpace(hops[index]))
		if !ok {
			break
		}
		peer = hop
		if !p.trusts(hop) {
			break
		}
	}
	return peer, true
}

func parseHostAddr(value string) (netip.Addr, bool) {
	if value == "" {
		return netip.Addr{}, false
	}
	if host, _, err := net.SplitHostPort(value); err == nil {
		value = host
	}
	addr, err := netip.ParseAddr(strings.Trim(value, "[]"))
	if err != nil {
		return netip.Addr{}, false
	}
	return addr.Unmap(), true
}

// networkOf is the block one party usually holds: a /24 of IPv4, a /64 of
// IPv6. Limits count per network so one host cannot rotate addresses.
func networkOf(addr netip.Addr) string {
	bits := 24
	if addr.Is6() {
		bits = 64
	}
	prefix, err := addr.Prefix(bits)
	if err != nil {
		return addr.String()
	}
	return prefix.String()
}
