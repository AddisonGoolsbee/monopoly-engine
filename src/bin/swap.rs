use monopoly_engine::net::Net;
/// swap MAIN HAGGLER OUT: the main net from one file with the haggler from another.
fn main() { let a: Vec<String> = std::env::args().collect(); let mut n = Net::load(&a[1]).unwrap(); n.haggler = Net::load(&a[2]).unwrap().haggler; n.save(&a[3]).unwrap(); }
